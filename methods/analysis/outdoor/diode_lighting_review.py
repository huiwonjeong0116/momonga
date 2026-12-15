"""Build a review inventory from saved visual annotations; no automatic classifier."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
DATE = '2026-12-12'
OUT = ROOT / 'results/studies/lighting'
LABELS = OUT / f'diode_lighting_labels_{DATE}.json'
SPLIT = ROOT / 'third_party/marigold-v2/evaluation/data_split/diode_depth/diode_val_all_filename_list.txt'
DEV = ROOT / 'data/dev/diode_dev100.txt'
TEST = ROOT / 'data/test/diode_rest671.txt'
DATA = ROOT / 'cache/mskim/data/diode'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    labels = json.loads(LABELS.read_text())
    lines = SPLIT.read_text().splitlines()
    dev, test = ({int(x) for x in p.read_text().split()} for p in (DEV, TEST))
    assert len(lines) == 771 and len(dev) == 100 and len(test) == 671
    assert not dev & test and dev | test == set(range(771))
    for kind in ('flare', 'backlight'):
        a, b = (labels[kind + '_' + level] for level in ('clear', 'possible'))
        assert len(set(a)) == len(a) and len(set(b)) == len(b)
        assert not set(a) & set(b)
        assert set(a + b) <= set(range(771))
    # Fixed IDs from the 100-image enlarged review, independent of ignored cache files.
    reviewed = {13,18,27,38,47,114,115,126,127,131,140,151,152,154,157,158,159,160,166,169,171,182,185,186,238,243,256,271,273,330,336,338,346,349,350,362,375,377,406,424,431,440,447,450,455,461,468,475,486,561,580,589,659,676,690,691,694,697,698,699,702,704,705,708,712,713,715,717,718,721,723,725,726,730,731,732,733,735,736,737,739,740,741,743,746,748,752,754,755,757,758,759,760,762,763,765,766,767,768,769}
    rows = []
    for i, line in enumerate(lines):
        rgb = line.split()[0]
        path = DATA / rgb
        assert path.is_file(), path
        flags = {}
        for kind in ('flare', 'backlight'):
            flags[kind] = next((level for level in ('clear', 'possible') if i in labels[kind + '_' + level]), 'not_detected')
        clear = 'clear' in flags.values()
        possible = 'possible' in flags.values()
        notes = []
        if str(i) in labels['notes']:
            notes.append(labels['notes'][str(i)])
        elif flags['flare'] == 'possible':
            notes.append('조명 주변 강한 halo/bloom; 광학 플레어 여부 불확실')
        if flags['backlight'] == 'clear':
            notes.append('밝은 후방 광원/창문과 어두운 전경 또는 강한 입사광의 시각적 징후')
        elif flags['backlight'] == 'possible':
            notes.append('밝은 배경/광원과 전경의 대비; 광원 방향 또는 역광 강도 불확실')
        if not notes:
            notes.append('검수에서 뚜렷한 대상 징후 미검출; 부재를 보증하지 않음')
        rows.append(dict(index=i, domain='indoor' if rgb.startswith('indoors/') else 'outdoor', split='dev100' if i in dev else 'rest671', rgb_path=rgb, rgb_sha256=sha(path), scene=Path(rgb).parts[1], scan=Path(rgb).parts[2], **flags, union='clear' if clear else 'possible_only' if possible else 'not_detected', review_level='original_1024' if i in labels['original_resolution_reviewed'] else 'enlarged_512' if i in reviewed else 'contact_sheet_253', notes='; '.join(notes)))
    csv_path = OUT / f'diode_lighting_review_{DATE}.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summaries = []
    for split in ('all771', 'rest671', 'dev100'):
        for domain in ('all', 'indoor', 'outdoor'):
            subset = [r for r in rows if (split == 'all771' or r['split'] == split) and (domain == 'all' or r['domain'] == domain)]
            summaries.append(dict(split=split, domain=domain, n=len(subset), flare_clear=sum(r['flare'] == 'clear' for r in subset), backlight_clear=sum(r['backlight'] == 'clear' for r in subset), both_clear=sum(r['flare'] == r['backlight'] == 'clear' for r in subset), union_clear=sum(r['union'] == 'clear' for r in subset), possible_only=sum(r['union'] == 'possible_only' for r in subset)))
    provenance = dict(review_date_kst=DATE, reviewer='Codex visual screening; not human consensus or official annotation', repo_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(), source_hashes={str(p.relative_to(ROOT)): sha(p) for p in (SPLIT, DEV, TEST, LABELS)}, seed=None, seed_reason='Deterministic enumeration; no inference or random selection', model_inference=False, gpu_used=False, screening_images=771, enlarged_images=len(reviewed), original_images=labels['original_resolution_reviewed'], summaries=summaries)
    (OUT / f'diode_lighting_summary_{DATE}.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))
    for domain in ('indoor', 'outdoor'):
        subset = [r for r in rows if r['domain'] == domain and r['flare'] == 'clear']
        print(domain, 'clear flare indices:', [r['index'] for r in subset])
        print(domain, 'clear flare scene/scan groups:', sorted({(r['scene'], r['scan']) for r in subset}))

if __name__ == '__main__':
    main()
