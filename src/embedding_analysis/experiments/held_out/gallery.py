"""Three linked galleries: main results, sensitivity, and paired local maps."""
from pathlib import Path
from html import escape
import re
import json

from .config import default_config
from .validation import digest


PAGES = [('index.html', '主结果'), ('index_sensitivity.html', 'k / M sensitivity'),
         ('index_local.html', 'MDS / t-SNE')]
MAIN = [('centroid_nae_bands.png', 'Family-centroid NAE bands'),
        ('acceptance_rejection_full.png', 'Acceptance–rejection · full'),
        ('acceptance_rejection_zoom.png', 'Acceptance–rejection · zoom'),
        ('rejection95_errorbars.png', 'Rejection at 95% calibration'),
        ('nie_mean_errorbars.png', 'Mean NIE'),
        ('arrows_centroid_nae_rejection95.png', 'Centroid NAE × R95'),
        ('arrows_centroid_nae_mean_nie.png', 'Centroid NAE × mean NIE'),
        ('paired_absolute_values.png', 'Paired absolute values · R95'),
        ('paired_absolute_values_nie.png', 'Paired absolute values · NIE'),
        ('paired_family_effects.png', 'Paired family effects · R95'),
        ('paired_family_effects_nie.png', 'Paired family effects · NIE')]
CSS = '''
*{box-sizing:border-box}body{font:16px/1.5 Arial,sans-serif;margin:0;color:#222;background:#f6f7f9}
header,main{max-width:2400px;margin:auto;padding:24px 32px}header{padding-bottom:8px}
h1{font-size:26px;margin:8px 0}header p{margin:8px 0;color:#666}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}nav a{padding:8px 16px;border:1px solid #ccc;border-radius:6px;background:white;color:#333;text-decoration:none}
nav a[aria-current=page]{background:#26374b;color:white;border-color:#26374b}
.grid,.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
article{background:white;border:1px solid #ddd;border-radius:6px;padding:16px;min-width:0}
h2{font-size:20px;margin:0 0 12px}h3{font-size:16px;margin:0 0 12px}
article a{display:block}img{width:100%;height:auto;display:block}a{color:#315d86}
.compact-figure a{position:relative;aspect-ratio:1}
.compact-figure img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
section{margin-bottom:30px;scroll-margin-top:20px}.jump{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:24px}
.jump a{background:white;border:1px solid #ddd;padding:4px 10px;border-radius:4px;text-decoration:none}
.empty{padding:32px;color:#777}.triple{grid-template-columns:repeat(3,minmax(0,1fr))}.pair-scroll{overflow-x:auto}.pair-scroll .pair{min-width:760px}
@media(max-width:760px){header,main{padding:16px}.grid{grid-template-columns:1fr}h1{font-size:23px}}
'''


def _card(output, relative, title, available):
    path = output/'figures'/relative
    if relative not in available:
        return f'<article><h3>{escape(title)}</h3><p class="empty">尚未生成</p></article>'
    url = escape(path.relative_to(output).as_posix(), quote=True)
    title = escape(title)
    card_class = ' class="compact-figure"' if relative in ['rejection95_errorbars.png', 'nie_mean_errorbars.png'] else ''
    return (f'<article{card_class}><h3>{title}</h3><a href="{url}" target="_blank" rel="noopener" title="打开原图">'
            f'<img src="{url}" loading="lazy" alt="{title}"></a></article>')


def _page(output, name, title, description, content):
    navigation = ''.join(f'<a href="{file}"'+(' aria-current="page"' if file==name else '')+
                         f'>{escape(label)}</a>' for file,label in PAGES)
    html = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)} · Held-out family evaluation</title><style>{CSS}</style></head><body>'
            f'<header><h1>{escape(title)}</h1><nav aria-label="图集导航">{navigation}</nav>'
            f'<p>{escape(description)} · 点击图片打开原图</p></header><main>{content}</main></body></html>')
    (output/name).write_text(html, encoding='utf-8')


def _family_key(family, class_order):
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", family)
    if match:
        cls, number = match.groups()
        rank = class_order.index(cls) if cls in class_order else len(class_order)
        return rank, int(number), family
    return len(class_order) + 1, 0, family


def published_figures(output):
    """Use current export manifests; ignore stale PNGs left by older parameter grids."""
    available = set()
    for name in ['figure_manifest.json', 'absolute_figure_manifest.json', 'arrow_figure_manifest.json', 'local_figure_manifest.json']:
        path = output / 'artifacts/audit' / name
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        inputs = manifest.get('input_sha256', {}) if isinstance(manifest, dict) else {}
        if any(not (output / key).is_file() or digest(output / key) != value
               for key, value in inputs.items()):
            continue
        entries = manifest['outputs'] if isinstance(manifest, dict) else manifest
        for entry in entries:
            image = output / entry['path']
            if image.is_file() and digest(image) == entry['sha256']:
                available.add(image.relative_to(output / 'figures').as_posix())
    return available


def build_gallery(output):
    output = Path(output)
    available = published_figures(output)
    def card(relative, title):
        return _card(output, relative, title, available)
    style_path = output / 'artifacts/audit/plotting_config.json'
    if not style_path.is_file():
        style_path = default_config('plotting.json')
    class_order = json.loads(style_path.read_text())['class_order']
    main = '<div class="grid">'+''.join(card(file,title) for file,title in MAIN)+'</div>'
    _page(output,'index.html','主结果',f'{len(MAIN)} 张统计图 · 完整 train reference',main)
    sensitivity = '<section><h2>总览</h2><div class="pair-scroll"><div class="pair triple">'
    sensitivity += card('k_sensitivity/all_k_per_family.png','k sensitivity · Rejection')
    sensitivity += card('k_sensitivity_nie/all_k_per_family.png','k sensitivity · Mean NIE')
    sensitivity += card('m_sensitivity/all_M_per_family.png','M sensitivity · Family-centroid NAE')
    sensitivity += '</div></div></section>'
    sizes = set()
    for folder,prefix in [('k_sensitivity','k'),('m_sensitivity','M')]:
        for path in [Path(name) for name in available if Path(name).parent.as_posix() == folder]:
            match = re.fullmatch(prefix+r'(\d+)_per_family',path.stem)
            if match: sizes.add(int(match.group(1)))
    for size in sorted(sizes):
        sensitivity += f'<section><h2>k = {size} / M = {size}</h2><div class="pair-scroll"><div class="pair triple">'
        sensitivity += card(f'k_sensitivity/k{size:02d}_per_family.png',f'Rejection · k = {size}')
        sensitivity += card(f'k_sensitivity_nie/k{size:02d}_per_family.png',f'Mean NIE · k = {size}')
        sensitivity += card(f'm_sensitivity/M{size:02d}_per_family.png',f'Family-centroid NAE · M = {size}')
        sensitivity += '</div></div></section>'
    _page(output,'index_sensitivity.html','k / M sensitivity','从左到右：rejection、mean NIE、family-centroid NAE',sensitivity)
    families = set()
    for method in ['mds','tsne']:
        families.update(Path(name).stem for name in available
                        if Path(name).parent.as_posix() == f'local_{method}_shared_scale')
    families = sorted(families,key=lambda family: _family_key(family, class_order))
    local = '<div class="jump" aria-label="Family 快速跳转">'+''.join(
        f'<a href="#family-{escape(f,quote=True)}">{escape(f)}</a>' for f in families)+'</div>'
    for family in families:
        local += f'<section class="family-row" id="family-{escape(family,quote=True)}"><h2>{escape(family)}</h2><div class="pair-scroll"><div class="pair">'
        local += card(f'local_mds_shared_scale/{family}.png',f'{family} · MDS')
        local += card(f'local_tsne_shared_scale/{family}.png',f'{family} · t-SNE')
        local += '</div></div></section>'
    if not families: local += '<p class="empty">局部图尚未生成。</p>'
    _page(output,'index_local.html','MDS / t-SNE',f'{len(families)} 个 family · 每行左侧 MDS，右侧 t-SNE；窄屏可横向滚动',local)
