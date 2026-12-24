"""Download the Franka Panda meshes used by assets/panda.xml.

The meshes come from MuJoCo Menagerie (Apache-2.0) and are not stored in this
repository. They are fetched at a pinned commit into
``panda_tabletop/assets/assets/``.

Usage:
    python -m panda_tabletop.download_assets
"""

import os
import re
import sys
import urllib.request

MENAGERIE_COMMIT = '0b8773ab17a2472e819ac366cd9f73d4df352435'
_BASE_URL = (
    'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/'
    f'{MENAGERIE_COMMIT}/franka_emika_panda/assets/'
)
_ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'assets')
MESH_DIR = os.path.join(_ASSETS_DIR, 'assets')


def required_meshes():
    """Mesh file names referenced by panda.xml."""
    with open(os.path.join(_ASSETS_DIR, 'panda.xml')) as f:
        return sorted(set(re.findall(r'<mesh[^>]*\bfile="([^"]+)"', f.read())))


def missing_meshes():
    return [n for n in required_meshes() if not os.path.isfile(os.path.join(MESH_DIR, n))]


def download(retries=3):
    os.makedirs(MESH_DIR, exist_ok=True)
    todo = missing_meshes()
    if not todo:
        print(f'All {len(required_meshes())} Panda meshes already present in {MESH_DIR}')
        return
    for i, name in enumerate(todo, 1):
        dst = os.path.join(MESH_DIR, name)
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(_BASE_URL + name, timeout=60) as r:
                    data = r.read()
                with open(dst + '.part', 'wb') as f:
                    f.write(data)
                os.replace(dst + '.part', dst)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == retries:
                    sys.exit(f'Failed to download {name}: {e!r}. Re-run to resume.')
        print(f'[{i}/{len(todo)}] {name}')
    print(f'Done: meshes in {MESH_DIR}')


if __name__ == '__main__':
    download()
