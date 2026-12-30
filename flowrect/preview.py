"""Row labels for the five-row training preview grid."""

from PIL import Image, ImageDraw, ImageFont

ROW_LABELS = ("Original", "Anchored", "Normalized\nResidual", "Attacked", "Rectified")


def label_preview(grid, padding=2):
    """Extend a torchvision grid to the left, preserving all image pixels."""
    stride = (grid.height - padding) // len(ROW_LABELS)
    size = max(11, round(stride * 0.085))
    for face in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(face, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()

    def render_line(text):
        left, top, right, bottom = font.getbbox(text)
        mask = Image.new("L", (right - left, bottom - top))
        ImageDraw.Draw(mask).text((-left, -top), text, fill=255, font=font)
        if mask.height < size // 2:
            height = round(size * 0.8)
            mask = mask.resize((round(mask.width * height / mask.height), height))
        return mask

    labels = [[render_line(line) for line in text.splitlines()] for text in ROW_LABELS]
    max_width = max(lines[0].width for lines in labels if len(lines) == 1)
    width = max_width + size
    result = Image.new("RGB", (width + grid.width, grid.height), "#172331")
    result.paste(grid, (width, 0))
    draw = ImageDraw.Draw(result)
    for i, lines in enumerate(labels):
        y = padding + i * stride
        if i:
            draw.rectangle((0, y - padding, width - 1, y - 1), fill="#415163")
        scale = min(1.0, max_width / max(line.width for line in lines))
        if scale < 1:
            lines = [line.resize((round(line.width * scale), round(line.height * scale)))
                     for line in lines]
        gap = round(size * 0.25)
        height = sum(line.height for line in lines) + gap * (len(lines) - 1)
        top = y + (stride - padding - height) // 2
        for mask in lines:
            x = (width - mask.width) // 2
            result.paste("#f7fafc", (x, top, x + mask.width, top + mask.height), mask)
            top += mask.height + gap
    return result
