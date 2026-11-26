# Third-party notices

cuArms's own code is under the license in [LICENSE](LICENSE). The example data below comes
from, or is derived from, third-party work under its own terms.

## Example robot models and data

| Files | Source | License |
|---|---|---|
| `applications/models/panda_weldtool/meshes/` | RoboBallet's weld tool (Copyright 2025 Google LLC) | CC-BY-4.0 |
| `applications/roboballet_data/` (workpiece boxes, weld targets, IK solutions) | RoboBallet's evaluation scenes and task sets (Copyright 2025 Google LLC) | CC-BY-4.0 |
| `applications/models/panda_weldtool/panda_weldtool.urdf` | Franka Emika Panda description (franka_ros, as packaged by cuRobo), with RoboBallet's weld tool | Apache-2.0; CC-BY-4.0 for the tool |
| `applications/models/panda_weldtool/panda_weldtool.yml` collision spheres | VAMP's Panda spheres (KavrakiLab/vamp), and spheres fitted to the weld tool | Apache-2.0 |
| `applications/tabletop_data/` | Tabletop scenes generated for the cuArms paper | as cuArms |

RoboBallet: Copyright 2025 Google LLC. "All software is licensed under the Apache License,
Version 2.0; all other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY)" (https://creativecommons.org/licenses/by/4.0/legalcode). The
files above are converted from RoboBallet's materials (meshes copied; scenes, targets, and IK
solutions re-saved as arrays).

## Rendered demonstration GIFs

`docs/media/tabletop_pack4.gif` and `docs/media/roboballet_4r10t.gif` were
rendered directly with cuArms. Their creator confirmed that the scene assets used
for these two animations were limited to the Panda model and RoboBallet's Panda
welding workcell, with no additional third-party models, textures or images.

The depicted Franka/Panda material retains its Apache-2.0 terms. The depicted
RoboBallet weld-tool and workcell material is attributed to Google LLC,
Copyright 2025, under CC-BY-4.0. See the source references, adaptations and
retained notices below, and the complete license texts in
`LICENSES/Apache-2.0.txt` and `LICENSES/CC-BY-4.0.txt`. Rendering the animations
with cuArms does not replace the underlying materials' third-party terms.

## Dependencies with notable terms

- **Video encoders** are not shipped or required. GIF output works as installed; other video
  formats use whichever imageio backend you install, under that backend's codec licenses.

## Retained third-party license texts and provenance

The NVIDIA License, 22 March 2022, for cuArms does not replace the third-party terms
identified above. Complete copies of the applicable third-party licenses are
included in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and
[LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt).

### RoboBallet weld tool, scenes and task data

Original work: *RoboBallet: Planning for Multi-Robot Reaching with Graph Neural
Networks and Reinforcement Learning*. Copyright 2025 Google LLC.

Published source release: <https://doi.org/10.5281/zenodo.16546403>.
The release's README licenses software under Apache-2.0 and other materials under
CC-BY-4.0. The weld-tool meshes/materials and example scene/task data identified
above retain their CC-BY-4.0 terms.

Corresponding weld-tool source files are also available in this pinned source
mirror:
<https://github.com/paichichi/roboballet/tree/10fae0c4dc6bef2fab441a176d818f35582d0e35/data/mujoco_world/assets/franka_emika_panda/tool>.
The mesh and material files are copied without modification. Scene, target and IK
data are converted and re-serialized into the JSON and NumPy files listed above.
The Panda description is adapted to attach the weld tool and use cuArms asset paths.

### Franka Emika Panda description

The Panda description was adapted from the franka_ros 0.7.0 assets packaged by
cuRobo at commit `a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9`:
<https://github.com/NVlabs/curobo/blob/a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9/LICENSE_ASSETS>.
Its seven arm-joint declarations retain the upstream numerical parameters; the
weld-tool attachment and asset paths are adapted for cuArms.

The upstream franka_ros NOTICE is retained below. Source:
<https://github.com/frankarobotics/franka_ros/blob/17a4ad25ee0581a028e06c41884080896bc28298/NOTICE>.

```text
franka_ros

Copyright 2017 Franka Emika GmbH

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### VAMP Panda collision spheres

The Panda link collision-sphere centers and radii are taken from the VAMP project
(KavrakiLab), under Apache-2.0:
<https://github.com/KavrakiLab/vamp/blob/27cb9b66ebd8d101ce88d330f3b028398afc1cfa/resources/panda/panda_spherized.urdf>.
cuArms translates that sphere representation into its robot configuration and adds
spheres fitted to the weld tool.

These notices cover the embedded third-party material identified here. Separately
installed dependencies retain their own license terms; the Apache-2.0 copy above
is not a substitute for their individual licenses or exceptions.
