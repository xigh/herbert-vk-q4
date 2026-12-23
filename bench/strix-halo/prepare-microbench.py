"""Extract the archived 780M listings and prepare target-specific copies."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil


class Listings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = None
        self.sources = {}

    def handle_starttag(self, tag, attrs):
        if tag == 'code' and 'id' in dict(attrs):
            self.active = dict(attrs)['id']
            if self.active in self.sources:
                raise ValueError(f'Duplicate listing: {self.active}')
            self.sources[self.active] = []

    def handle_data(self, data):
        if self.active is not None:
            self.sources[self.active].append(data)

    def handle_endtag(self, tag):
        if tag == 'code':
            self.active = None


def target(source, name, arch):
    if arch == 'gfx1103':
        return source
    # Prefer the exact HSA agent, and use the Vulkan name and PCI vendor on Strix Halo.
    source = source.replace('gfx1103', arch)
    source = source.replace('props.deviceID == 0x15bf', 'strstr(props.deviceName, "8060S") != NULL')
    source = source.replace('Radeon 780M 1002:15bf unavailable', 'Radeon 8060S unavailable')
    if name.endswith('.s'):
        # GFX11.5 requires an explicit low-half VGPR operand for these conversions.
        source = re.sub(r'(\bv_cvt_f32_f16\s+v\d+,\s*v\d+)(?![\d.])', r'\1.l', source)
        source = re.sub(r'(\bv_cvt_f16_f32\s+v\d+)(?=,)', r'\1.l', source)
    if '#include <hsa/hsa.h>' in source and 'find_gpu' in source:
        marker = '    *(hsa_agent_t *)result = agent;'
        assert source.count(marker) == 1, name
        source = source.replace(marker, f'''    char name[64];
    CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name));
    if (strcmp(name, "{arch}") != 0)
        return HSA_STATUS_SUCCESS;
{marker}''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arch', choices=('gfx1103', 'gfx1151'), default='gfx1151')
    args = parser.parse_args()
    bench = Path(__file__).resolve().parents[1]
    archive = bench / 'rdna3-isa-mini'
    args.output.mkdir()
    manifest = []
    for case, number in [('vector-add', 3), ('softmax-vulkan', 8), ('softmax-native', 9),
                         ('softmax-ablation', 10), ('router', 11), ('router-tree', 13),
                         ('exec-mask', 2)]:
        path = args.output / case
        path.mkdir()
        if case in ('vector-add', 'exec-mask'):
            if case == 'vector-add':
                # Mini 003 embeds its two sources by heading instead of element ID.
                html = (archive / 'mini-780m-003.html').read_text()
                blocks = re.findall(r'<pre class="source"><code>(.*?)</code></pre>', html, re.S)
                assert len(blocks) == 2
                parser = Listings()
                for name, block in zip(('vector-add.s', 'vector-add.c'), blocks):
                    parser.feed(f'<code id="{name}">{block}</code>')
                listings = {name: ''.join(parts) for name, parts in parser.sources.items()}
            else:
                listings = {name: (archive / name).read_text()
                            for name in ('mini-780m-002.s', 'mini-780m-002.c')}
        else:
            parser = Listings()
            parser.feed((archive / f'mini-780m-{number:03}.html').read_text())
            listings = {name: ''.join(parts) for name, parts in parser.sources.items()}
        if not listings:
            raise ValueError(f'No archived listings for Mini {number:03}')
        for name, source in listings.items():
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Unsafe listing name: {name}')
            dest = path / name
            dest.write_text(target(source, name, args.arch))
            manifest.append(dest)
        if case == 'router':
            for width in (32, 64):
                name = f'moe_route_qwen_sg_256_k8_sg{width}.spv'
                dest = path / name
                shutil.copyfile(bench / 'qwen4-35b/mini/e11/replay/spv' / name, dest)
                manifest.append(dest)
    (args.output / 'SHA256SUMS').write_text(''.join(
        f'{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(args.output)}\n'
        for path in sorted(manifest)))


if __name__ == '__main__':
    main()
