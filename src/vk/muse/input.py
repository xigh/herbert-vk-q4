"""Jinja and media I/O for the Rust CLI. No model code or weights are loaded."""
import datetime
import itertools
import json
import math
import re
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment


def fail(message):
    raise ValueError(message)


def render(context, template):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda obj, **kwargs: json.dumps(obj, ensure_ascii=False, **kwargs)
    env.globals.update(raise_exception=fail, strftime_now=lambda fmt: datetime.date.today().strftime(fmt))
    # Generation tags mark training loss spans and render no text.
    template = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", template)
    return env.from_string(template).render(**context, bos_token="<|begin_of_text|>", add_generation_prompt=True)


def grid(h, w, limit):
    y, x = h / 28, w / 28
    if y*x > limit:
        y = math.sqrt(limit / (w/h))
        x = y * (w/h)
    options = set(itertools.product([math.floor(y), math.ceil(y)], [math.floor(x), math.ceil(x)]))
    choices = [(a, b) for a, b in options if a >= 1 and b >= 1 and a*b <= limit]
    if not choices:
        choices = [(min(limit, max(1, round(y))), min(limit, max(1, round(x))))]
    a, b = min(choices, key=lambda pair: abs(pair[0]/pair[1]-h/w))
    return 2*a, 2*b


def video(path):
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 24)
        count = stream.frames or sum(1 for _ in container.decode(stream))
        if not count:
            fail("empty video")
        samples = min(count, max(2, min(int(count*2/fps), 600, count)//2*2))
        keep = {i*(count-1)//max(1, samples-1) for i in range(samples)}
    with av.open(path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in keep:
                yield i/fps, frame.to_image()


def patches(images, h, w):
    import numpy as np
    from PIL import Image
    rgb = np.stack([np.asarray(im.convert("RGB").resize((w*14, h*14), Image.Resampling.LANCZOS))
                    for im in images])
    # [grid_y,grid_x,temporal,RGB,patch_y,patch_x]
    return rgb.reshape(2, h, 14, w, 14, 3).transpose(1, 3, 0, 5, 2, 4).tobytes()


def main():
    args = json.load(sys.stdin)
    for key in ("messages", "tools", "response_format"):
        if isinstance(args["context"][key], str):
            args["context"][key] = json.loads(args["context"][key])
    text = render(args["context"], args["template"])
    files = {key: iter(args[key]) for key in ["image", "video"]}
    blocks = []
    grids = []

    def replace(token):
        if token.group() == "<|patch|>":
            from PIL import Image, ImageOps
            with Image.open(next(files["image"])) as im:
                im = ImageOps.exif_transpose(im)
                h, w = grid(im.height, im.width, 4096)
                blocks.append(patches([im, im], h, w))
                grids.append([h, w])
            return "<|image_start|>" + "<|patch|>"*(h*w//4) + "<|image_end|>"
        frames = video(next(files["video"]))
        parts = []
        for ts, first in frames:
            second = next(frames, (ts, first))[1]
            h, w = grid(first.height, first.width, 256)
            grids.append([h, w])
            blocks.append(patches([first, second], h, w))
            parts.append(f"Time: {ts:.1f}s" + "<|video|>"*(h*w//4))
        return "<|vid_start|>" + "<|vid_frame_separator|>".join(parts) + "<|vid_end|>"

    text = re.sub(r"<\|patch\|>|<\|video\|>", replace, text)
    if any(list(it) for it in files.values()):
        fail("more media files than placeholders")
    print(json.dumps([text, grids]), flush=True)
    for block in blocks:
        sys.stdout.buffer.write(block)


if __name__ == "__main__":
    main()
