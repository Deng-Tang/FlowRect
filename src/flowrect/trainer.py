import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import utils

from .data import CocoImageFolder
from .losses import calc_psnr_from_mse, flow_smoothness, ssim_loss
from .models import (
    CoarseToFineFlowDecoder,
    ContentAdaptiveEncoder,
    warp_with_flow,
)
from .training_attacks import apply_training_attack, stage_for_epoch


@torch.no_grad()
def run_eval(encoder, decoder, loader, args, device, epoch):
    encoder.eval()
    decoder.eval()
    total = {"mse_img": 0.0, "psnr": 0.0, "align": 0.0, "ssim": 0.0}
    batches = 0
    for image, _ in loader:
        image = image.to(device, non_blocking=True)
        watermarked, _, _ = encoder(image)
        attacked, _, _, _, _ = apply_training_attack(
            watermarked, epoch, args
        )
        flow, _ = decoder(attacked)
        corrected = warp_with_flow(attacked, flow)
        mse_image = F.mse_loss(watermarked, image)
        total["mse_img"] += mse_image.item()
        total["psnr"] += calc_psnr_from_mse(mse_image).item()
        total["align"] += F.mse_loss(corrected, watermarked).item()
        total["ssim"] += 1.0 - 2.0 * ssim_loss(watermarked, image).item()
        batches += 1
        if batches >= args.val_batches:
            break
    return {key: value / max(1, batches) for key, value in total.items()}


@torch.no_grad()
def save_visual(
    save_dir,
    step,
    image,
    watermarked,
    residual,
    attacked,
    corrected,
    alpha,
):
    count = min(4, image.size(0))
    residual_visual = torch.clamp(
        residual[:count] / (2 * alpha + 1e-8) + 0.5, 0, 1
    )
    grid = torch.cat(
        [
            image[:count],
            watermarked[:count],
            residual_visual,
            attacked[:count],
            corrected[:count],
        ],
        dim=0,
    )
    utils.save_image(
        grid, save_dir / "vis" / f"step_{step:06d}.png", nrow=count
    )


def train(args):
    torch.backends.cudnn.benchmark = True
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    save_dir = Path(args.save_dir)
    (save_dir / "vis").mkdir(parents=True, exist_ok=True)

    dataset = CocoImageFolder(args.coco_dir, args.img_size, args.max_images)
    validation_length = (
        max(1, int(len(dataset) * args.val_ratio))
        if len(dataset) > 20
        else max(1, len(dataset) // 10)
    )
    training_length = len(dataset) - validation_length
    if training_length < 1:
        raise RuntimeError("Dataset is too small for a train/validation split.")
    training_set, validation_set = random_split(
        dataset,
        [training_length, validation_length],
        generator=torch.Generator().manual_seed(args.seed),
    )
    training_loader = DataLoader(
        training_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    encoder = ContentAdaptiveEncoder(args.alpha, args.base).to(device)
    decoder = CoarseToFineFlowDecoder(args.base, args.max_flow).to(device)
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=args.amp and device.type == "cuda"
    )

    total_epochs = args.stage1_epochs + args.stage2_epochs
    global_step, start_epoch, best_validation = 0, 1, float("inf")
    attack_counts = Counter()
    if args.resume:
        checkpoint_path = Path(args.resume)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {checkpoint_path}"
            )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(checkpoint["encoder"])
        decoder.load_state_dict(checkpoint["decoder"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        global_step = int(checkpoint.get("global_step", 0))
        best_validation = float(
            checkpoint.get("best_val", best_validation)
        )
        attack_counts.update(checkpoint.get("attack_counts", {}))
        start_epoch = int(checkpoint["epoch"]) + 1
        if start_epoch > total_epochs:
            print("Checkpoint already reached the requested epoch count.")
            return

    print(f"device={device}")
    print(
        f"train_images={len(training_set)} val_images={len(validation_set)}"
    )
    print(f"output={save_dir.resolve()}")
    for epoch in range(start_epoch, total_epochs + 1):
        encoder.train()
        decoder.train()
        epoch_stage, epoch_strength, epoch_compound = stage_for_epoch(
            epoch, args
        )
        print(
            f"[epoch] {epoch:03d}/{total_epochs:03d} "
            f"stage={epoch_stage} strength={epoch_strength:.3f} "
            f"compound_prob={epoch_compound:.2f}"
        )
        for image, _paths in training_loader:
            image = image.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(
                enabled=args.amp and device.type == "cuda"
            ):
                watermarked, residual, _gate = encoder(image)
                (
                    attacked,
                    attack_name,
                    stage_name,
                    attack_strength,
                    compound_probability,
                ) = apply_training_attack(watermarked, epoch, args)
                flow, _ = decoder(attacked)
                corrected = warp_with_flow(attacked, flow)

                mse_image = F.mse_loss(watermarked, image)
                loss_ssim = ssim_loss(watermarked, image)
                loss_alignment = F.mse_loss(
                    corrected, watermarked.detach()
                )
                loss = (
                    args.w_align * loss_alignment
                    + args.w_mse * mse_image
                    + args.w_ssim * loss_ssim
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                parameters, args.grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            attack_counts[attack_name] += 1

            if global_step % args.log_every == 0:
                with torch.no_grad():
                    residual_l1 = residual.abs().mean()
                    flow_magnitude = flow.abs().mean()
                    flow_smooth = flow_smoothness(flow, attacked)
                common_attacks = ",".join(
                    f"{name}:{count}"
                    for name, count in attack_counts.most_common(3)
                )
                print(
                    f"epoch={epoch:03d} step={global_step:07d} "
                    f"stage={stage_name} strength={attack_strength:.3f} "
                    f"compound={compound_probability:.2f} "
                    f"attack={attack_name} common={common_attacks} "
                    f"loss={loss.item():.6f} "
                    f"align={loss_alignment.item():.6f} "
                    f"psnr={calc_psnr_from_mse(mse_image.detach()).item():.2f} "
                    f"mse={mse_image.item():.8f} "
                    f"ssim_loss={loss_ssim.item():.5f} "
                    f"res_l1={residual_l1.item():.6f} "
                    f"flow={flow_magnitude.item():.5f} "
                    f"smooth={flow_smooth.item():.5f}"
                )
            if global_step % args.vis_every == 0:
                save_visual(
                    save_dir,
                    global_step,
                    image,
                    watermarked,
                    residual,
                    attacked,
                    corrected,
                    args.alpha,
                )
            if global_step % args.eval_every == 0:
                validation = run_eval(
                    encoder,
                    decoder,
                    validation_loader,
                    args,
                    device,
                    epoch,
                )
                print(
                    f"[validation] step={global_step:07d} "
                    f"align={validation['align']:.6f} "
                    f"psnr={validation['psnr']:.2f} "
                    f"ssim={validation['ssim']:.4f} "
                    f"mse={validation['mse_img']:.8f}"
                )
                score = validation["align"] + max(
                    0.0, args.target_psnr - validation["psnr"]
                ) * 0.01
                if score < best_validation:
                    best_validation = score

        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "args": vars(args),
            "stage": epoch_stage,
            "attack_strength": epoch_strength,
            "compound_prob": epoch_compound,
            "best_val": best_validation,
            "attack_counts": dict(attack_counts),
        }
        torch.save(checkpoint, save_dir / "latest.pt")
    print("Training finished.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train the two-stage anchor and geometric rectifier."
    )
    parser.add_argument("--coco_dir", default="./data/coco/train2017")
    parser.add_argument("--save_dir", default="./runs/flowrect")
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.018)
    parser.add_argument("--max_flow", type=float, default=1.0)
    parser.add_argument("--target_psnr", type=float, default=36.0)
    parser.add_argument("--stage1_epochs", type=int, default=4)
    parser.add_argument("--stage2_epochs", type=int, default=36)
    parser.add_argument("--stage2_curriculum_epochs", type=int, default=4)
    parser.add_argument("--stage2_start_strength", type=float, default=0.60)
    parser.add_argument("--stage2_compound_prob", type=float, default=0.40)
    parser.add_argument("--secondary_strength_min", type=float, default=0.35)
    parser.add_argument("--secondary_strength_scale", type=float, default=0.55)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--w_align", type=float, default=1.35)
    parser.add_argument("--w_mse", type=float, default=8.0)
    parser.add_argument("--w_ssim", type=float, default=0.5)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--vis_every", type=int, default=5000)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--val_batches", type=int, default=20)
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if args.max_images == 0:
        args.max_images = None
    return args
