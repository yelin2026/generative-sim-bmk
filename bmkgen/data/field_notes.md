# Field notes for the doctors

Measured on real BMK runs, with the number that was measured and where. They are given to the layout doctor
(bmkgen/s5_doctor.py) and the execution doctor (bmkgen/exec_doctor.py) so an agent does not rediscover them a
sim round at a time. Every line is a measurement, not a guess; where something turned out not to predict
anything, that is said too. Add to this file when a run teaches something; do not add advice without a number.

## [general] what the agent should not spend a round on
- A geometry verdict is not a parameter problem. When nest_gate / cloth_gate have measured why the judge cannot
  pass, no knob in the catalogue moves it: say give_up and name the asset or the layout. 12-11 four sim rounds
  (about 30 minutes of a GPU) went on lift height and grip force while the real cause was 1.5 mm of clearance.
- Before proposing anything that costs a sim round, the deterministic checks cost about a second:
  `bmkgen.cli preflight <project>` reads the colliders, and `bmkgen.cli fit <project> --set path=v1,v2` searches
  scales, assets and positions against the preflight (and with --s5 against the layout stage).

## [grasp] AgiBot G2, 90-degree parallel gripper
- The jaws open 7.0 cm and 1 cm of that is margin, so a body grasp needs an outer diameter of 6.0 cm or less.
  Anything wider has to be a rim pinch, whatever the project file asks for.
- A rim pinch needs a wall of at least 5 mm, and the wall does not predict whether the pinch holds: walls of
  4.0, 7.4 and 11.4 mm slipped while 5.7 and 8.0 mm held. Only s1b decides. Since 12-12 it tries three sectors
  of the rim rather than the one that scored best, so "it failed" now means the rim, not the sector.
- Under about 20 g the jaws push the object away instead of closing on it; under 150 g a rim pinch tends to
  shove it. A tapered rim slides under the outer finger whatever the depth: 12-12 a plant pot moved 17 mm on
  all three sectors while the hold itself was perfect (2 mm sag, 1.5 deg). That is physics.grasp_push_mm, not
  a grip force problem.
- The smallest thing taken off a table so far is 5.5 x 3.2 cm, and it is picked up on every run.

## [nest_in] stacking bowls
- A nested pair needs about 1 cm of radial clearance (bind.min_gap_m). 1.5 mm looks right in the replay and
  fails the judge; 2 mm of IK slack does not make up for it.
- Scaling one model down a ladder is the reliable way to get three sizes: only 7 BEHAVIOR models have a ladder
  that clears 1 cm at every step. Across models there are 27 three-deep chains in the library, and the
  robowild pet bowl (27.1 cm) is the only container wide enough to be the bottom of one.
- Mixed chains need the middle bowl under about 15 cm or the fixed tabletop positions overlap, and a taller
  middle (8.2 cm against 5.0) can fail the stance clearance check where the shorter one passes.
- A handled bowl's origin is not on its bore axis; place by the AABB centre the judge reads.

## [posture] the human-posture filter (bmkgen/posture.py)
- Read the criterion, not the count: since 12-12 the rejection names it (elbow_flip, comfort, behind, cross,
  over_head) with its margin. "2 rows, comfort by 10 deg" and "419 rows, elbow_flip by 9.9 cm" are different
  problems that used to read the same.
- A tall container is the usual cause of elbow_flip: a 23.9 cm plant pot against bowls of 5-12 cm flipped the
  elbow up-and-inward on 256 IK rows. Swapping it for a bowl fixed it; no knob did.
- Switching the filter off is usually not the fix. On 12-12 both ST-2 layouts still failed, on plain IK in
  transit, with it off.

## [reach] G2 top-down at a table (bmkgen/data/reach_topdown.json)
- Leaning the waist further does not reach further. At a 0.75 m table the arm reaches 0.78 m ahead at waist
  -0.30, 0.70 m at -0.45 and 0.63 m at -0.60.
- The right arm reaches almost nothing at lat +0.10; the usable lateral band is about -0.40 to +0.05.

## [dfm_cloth] towels (bmkgen/cloth.py)
- fold: the far pinch sits half the towel's across-dimension beyond its centre, so the centre has to stay that
  much inside the reach band. sr33's DFM-2 drew 1500 layouts and kept none for want of this; the cap is
  layout.cloth_fwd_max and the preflight prints the value to use.
- cover: the towel's short side has to be at least 1.3x the opening (the two accepted BMKs sit at 1.50 and
  1.57) or the drape cannot keep the 70 % the judge counts.
- in: the opening has to be at least 0.5x the towel's short side and 0.4x its long side (DFM-1 is 17.0 cm over
  a 24 cm side) or the towel drapes over the rim.
- Node spacing must be 2 cm or finer: genie pins the nodes inside a 3 cm sphere, and a corner grasp needs more
  than one or two of them.

## [bridge] 搭桥 / 端平长条（phy_bridge，12-12 实测）

单夹爪要把一个长条端平放到两个墩子上，承重件必须同时满足四条，缺一就不是调参数能救的：

1. **夹取点在重心附近**。夹在边角上，物体必然绕夹点转到重心朝下。BEHAVIOR 托盘 avotsj（29 cm，三个
   夹取点都在 x=±0.09~0.13、物体半长 0.145）s1b 实测转 38.5 度、下坠 57 mm；把质量从 0.4 调到 0.1 kg，
   角度从 38.40 变成 38.46——静力学，不是参数。判据：`geom.antipodal_grasps` 的俯抓点里，要有离 XY 中心
   5 cm 以内的。
2. **夹取点离桌面够高**。毛巾杆 ibrplo 高 1.3 cm，平躺时四个前后位置全部「没有 IK 分支够得到夹取点」。
   `antipodal_grasps(support_clear=3 mm)` 放行的薄边，真夹爪进不去；实用下限约 2.5 cm。
3. **张开的夹爪进刀时不能扫到物体本身**。毛巾杆 kqrmrh 的中心夹取点（14.8 mm）陷在 5.8 cm 宽的杆体里，
   s5 判「every grasp branch sweeps the open gripper through the object」。安全做法是整抓：截面 ≤ 6.0 cm。
4. **平底**。库里能整抓的长条（crivoa 圆杆、各种调料瓶）全是圆的，放到平顶墩子上会滚，`tilted` 判据也
   会把滚动读成倾斜。

全库 598 个资产里没有一个原尺寸同时满足。可行解是**按形状找、再缩放**：挑长宽比 3-9、截面接近正方、体积
填充率高的实心条，缩放到截面 5.5 cm。blocks_022（6.0 x 1.5 x 1.5 实心块，填充率 1.00）放大 3.667 倍 =
22.1 x 5.5 x 5.5 cm，s5 一次过。

墩距要留量：`BRIDGE_OVERHANG_M` 3 cm，所以 22 cm 的条最多跨 16 cm。两墩必须等高（±5 mm）。

机器人不会在手里转物体（`place` 不改朝向，只跟底盘走），所以条的长轴在 bind.fixed 里就要摆成对着两墩的
连线——计划里写「抓起来转 90 度」的，直接改摆位。

## [general] 东西夹不夹得起来，1 秒就能问出来

`preflight.pickable(path, scale)` 返回俯抓位姿数和最宽的夹宽。碗杯之外的东西（托盘、板、条、盒）用它，
不要用 `nest.profile` 的径向逻辑——它对非回转体不说话。12-12 ST-3：三款木茶盘、实验室托盘、铝托盘、
BEHAVIOR 金属线托盘，全是 0 个可夹位姿（薄壳没有第二个面，或边沿贴着桌面），而整个 BMK 已经围着它们设计
好了。尺寸合适的 15 块桥板里只有 4 块能被夹起来。

## [general] 资产 `scale` 只信仿真里量出来的尺寸

项目里给资产写 `scale:`，以前是折进 USD 的 transform op 的。USD 这边怎么量都对（`geom.prim_mesh` 读的是合成后的
舞台），但 Isaac 那边不一定认：带 RigidBodyAPI 的根 prim 被对象加载器重新写 translate/orient/scale 时，我们那条
transform op 会被顶掉，物体就以**原始尺寸**进场。2026-12-12 ST-3 的 3.2 倍横杆就是这样——USD 19.25 cm，仿真里
6 cm，连跑三轮预言机都把杆放进两个墩之间，而不是架上去；三轮的 hook AABB 和静止时的质心高度都指着原尺寸。
同一天的碗（scale 0.66 / 0.436）却是对的，所以这事**按资产而异，不会报错**。

现在 s0_ingest 把 scale 烤进几何：逐个 gprim 改 `points` / `extent` / `size` / `radius` / `height`，并把子层
的 translate 一起乘上去，用 `over` 盖在引用之上；根 prim 自己的变换不动（它在 caller 的 M 里）。烤完会拿合成
包围盒自检一遍，差 1% 以上就报错——实例化（instanceable）的几何 override 盖不进去，那种资产只能在磁盘上先缩放。

**排查口诀**：物体行为不对且说不清时，先读 `runs/*/targets.json` 的 `objects_size`，拿它跟
`artifacts/s1b_physics/<id>.meta.json` 的 `size_m` 对一下。对不上，别再调质量和摩擦。
