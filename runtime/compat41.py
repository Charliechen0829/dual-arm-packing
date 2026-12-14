"""Adapt robosuite 1.5.2 Python bindings in the local isolated MuJoCo 4.1 environment."""
from importlib.metadata import distribution, version
from pathlib import Path
import sys

if sys.prefix==sys.base_prefix or not (Path(sys.prefix)/'pyvenv.cfg').exists():
    raise RuntimeError('requires isolated virtual environment')
if version('robosuite')!='1.5.2' or version('mujoco')!='4.1.0':
    raise ValueError("wrong versions for compatibility patch")
root=Path(distribution('robosuite').locate_file('robosuite')).resolve()
if not root.is_relative_to(Path(sys.prefix).resolve()):
    raise ValueError("robosuite is outside this environment")


def change(path, old, new):
    file=root/path
    s=file.read_text()
    if new in s:
        return
    if old not in s:
        raise ValueError(f'unexpected upstream code in {file}')
    file.write_text(s.replace(old,new))
    print(path,s.count(old),'changes')


change('utils/binding_utils.py','joint_type = self.jnt_type[joint_id]',
       'joint_type = int(self.jnt_type[joint_id])')
change('controllers/parts/controller.py','mujoco.mj_fullM(self.sim.model._model, mass_matrix, self.sim.data.qM)',
       'mujoco.mj_fullM(self.sim.model._model, self.sim.data._data, mass_matrix)')
# Restore the original contact multiplicity for convex gripper submeshes.
# Keep collision detection, physics stepping and all contacts enabled.
change("utils/binding_utils.py", "        self.model = MjModel(model)",
       "        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)\n        self.model = MjModel(model)")
