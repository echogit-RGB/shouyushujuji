"""生成「标准示例图」占位卡，保证简化版界面开箱可运行。

已存在的示例图（如官方数字图解 dataset/examples/ZERO~TEN.jpg）会被保留，
只对缺失的类别补生成占位卡。占位卡明确标注「待替换」。

用法：python src/make_examples.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from config import CLASSES, CN_FONT_CANDIDATES, EXAMPLE_DIR, HAND_TIPS, LABEL_CN

W, H = 320, 220


def font(size):
    for p in CN_FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=f) <= width:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def main():
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    f_title, f_body, f_note = font(30), font(17), font(14)
    for cls in CLASSES:
        out = EXAMPLE_DIR / (cls + ".jpg")
        if out.exists():
            print("已存在，保留", out)
            continue
        img = Image.new("RGB", (W, H), (238, 244, 252))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 6), fill=(32, 62, 108))
        d.rounded_rectangle((16, 20, W - 16, H - 20), radius=10,
                            fill=(255, 255, 255), outline=(190, 205, 226), width=2)
        d.text((30, 32), LABEL_CN.get(cls, cls), font=f_title, fill=(32, 62, 108))
        y = 82
        for line in wrap(d, "手形要点：" + HAND_TIPS.get(cls, ""), f_body, W - 62)[:3]:
            d.text((30, y), line, font=f_body, fill=(60, 72, 88))
            y += 24
        d.text((30, 162), "标准示例图（占位，待替换）", font=f_note, fill=(190, 70, 40))
        d.text((30, 184), "官方图示 / 自采标准图 → examples/%s.jpg" % cls,
               font=font(11), fill=(130, 140, 155))
        img.save(out, quality=90)
        print("已生成", out)
    print("完成：缺失的类别已补占位卡，已有示例图保持不变。")


if __name__ == "__main__":
    main()
