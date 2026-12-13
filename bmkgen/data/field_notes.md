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

## [general] 资产问题要在三道闸里拦住，别让它跑到预言机

12-12 一天之内两次：资产本身不对，但所有静态检查都放行，一路跑到预言机才以「抓不住」的面目出现，各烧掉
一小时以上。两次的根因不同，但形状一样——**流水线自己知道答案，只是没人把两个答案放在一起看**。

| 闸 | 位置 | 拦什么 | 代价 |
|---|---|---|---|
| 1 | `preflight`（1 秒，无仿真） | 要抓的物体一个抓取点都没有 | 0 |
| 2 | `s4_tasks` | s1b 抓取测试失败**或根本没跑**（s1 判了 non_graspable 就不会跑） | 0 |
| 3 | `s8_oracle` | 仿真里的物体尺寸和流水线认定的不一致 | 0，数都已经写好了 |

三条都是把已有的两个数相减，没有新的仿真开销。

**闸 1 的教训**：预检查必须和流水线用同一套判据。`preflight.pickable` 原来不传 `clear` /
`support_clear`，比 `s1_annotate` 宽松，于是放行了 `robodojo_stack_base_00000`（1 cm 底板 + 7 mm 脊，抓取面
离桌面只有 3-7 mm）。**比流水线宽松的预检查比没有预检查更糟**：它给人一个「已经查过了」的假象。

**闸 2 的教训**：「测试失败」和「测试没跑」是同一个答案。s1b 只在 s1 找到抓取点时才做抓取测试，所以
non_graspable 的资产一路畅通——没有东西可失败。

**闸 3 的教训**：流水线对资产的一切认知都来自 pxr 侧的合成舞台，仿真是同一份 USD 的另一个消费者，两者可以
不一致（见 `[general] 资产 scale`）。每个 episode 的 `targets.json` 里本来就有仿真实际的 AABB，和
`s1b_physics/<id>.meta.json` 的 `size_m` 一减就知道。不一致时这一轮的任何其他读数都没有意义——它跑的是另一
个场景——所以直接 blocking，别去解释失败原因。

[general] 选资产：先问库，再写项目
方案页上的资产名不是事实。精细操作这批里，计划页点名的 SimReady 件（teal_ribbed_rubber_105mm、
ribbed_mounting_base、tea_tray_narrow …）有一半在这台机器的资产库里根本不存在——页面是从另一份目录生成的。
照着页面写项目，第一轮必然白跑。

现在有 `bmkgen.cli scout`：按"角色"问整个库，而不是按名字找资产。

    python -m bmkgen.cli scout ring post          # 能当环 / 能当柱的分别有哪些
    python -m bmkgen.cli scout --pair ring:post   # 真能套上的配对，按径向间隙排序

它在 1260 个资产上跑一次约一分钟（48 核），按 (路径, mtime, scale) 缓存，之后每次查询是查字典。
测的东西和流水线用的是同一组常数（GRASP_MARGIN_M / GRASP_FINGER_CLEAR_M / GRASP_SUPPORT_CLEAR_M），
比流水线松的预检比没有预检更坏。

三个只有 scout 能提前看见的坑：

1. **朝向**。库里 BEHAVIOR 的 benchmark 系有一半是 Y-up。直接读原始文件，一个 11.5 cm 高的瓶子量出来是
   "6.5 × 11.5 × 6.5"，profile 就横着切。scout 先用 geom.norm_matrix(stage_axes) 归一化到 s0 的坐标系，
   和流水线看到的是同一个东西。
2. **碰撞体才算数**。环的洞如果只在渲染网格上、碰撞体是凸包，物理里它就是一块实心饼，什么都套不进去。
   截图、包围盒、渲染网格三样都看不出来。scout 两个都量，判据只认碰撞体（`hull_collider` 字段）。
3. **停在哪一层**。"柱子多高、环多大"回答不了"环会落到哪"。底座托住它、锥面卡住它、细颈上方的法兰直接拦死，
   三种形状同一个包围盒。scout.seat_profiles 从柱顶往下走半径剖面，返回每一格都还能过的最低高度。

什么时候用：拿到一个新 BMK 的任务定义，先跑 scout 把候选列出来，再写项目 yaml。不要反过来。

[general] 改了 yaml 还只 --force s5_layout，等于什么都没试
s5 的位姿不是从项目 yaml 读的，是从 `artifacts/s4_tasks/tasks.json` 里的 bind 读的。
所以这样扫位置：

    sed -i "s/at: {post: .../" proj.yaml
    bmkgen.cli run proj.yaml --only s5_layout --force s5_layout

**每一轮用的都是同一组旧坐标**。12-13 ST-4 上我连扫 9 组位置，9 组给出一模一样的拒绝文字
（"32 IK rows ... elbow_flip x15 by 1.4 cm"），一字不差——那串完全相同的数字就是它在告诉你
它根本没重新采样。改 bind 的任何东西，都要 `--force s4_tasks,s5_layout`；改 scale 还要加
`s0_ingest,s1_annotate,s1b_physics`（缩放在 s0 烘进几何）。

一个经验法则：**两组不同的输入给出逐字相同的失败信息，先怀疑缓存，别怀疑物理。**

[general] 拒绝原因会换层，换层就是进展
同一个 BMK 调不通时，拒绝的"种类"比次数有用。ST-4 一路是：

    plan:posture  ->（关掉姿态过滤器）plan:ik  ->（关掉 transit_obj_center）place_in 的 ik
    ->（改掉陈旧的 s4 缓存）clearance  ->（三个大圆物件减成两个）plan:posture  ->（扫位姿）通过

每一步都说明上一层已经不是瓶颈了。特别是：姿态过滤器看着像元凶（它报的数字最具体），
关掉之后 101 条分支仍然全挂在 transit 上——**它只是第一个开口说话的检查，不是原因**。
诊断的第一步永远是关掉最吵的那个过滤器，看问题还在不在。

[general] 套柱类任务：手从上面抓，就下不到柱子根部
环是俯抓拿的，手在环的正上方，离柱轴只有 6-7 cm。要把环送到柱底，手必须一路降到桌面高度，
而柱子就在旁边立着——柱子比环高出一截时，这个动作 IK 解不出来。
所以立柱高度不要远超过环（或环叠起来）的高度：柱高 ≈ 叠高 + 3~5 cm 就够，不是越高越壮观。
另：`transit_obj_center` 会把手送到 "目标点 + 抓取偏置"，环大的时候这个偏置有 6-9 cm，
足以把手推出可达带——transit 挂掉先量这个，不要先挪柱子。

[general] 桌面只有 0.48 m 深，三个大圆物件摆不下
ST-4 原计划两环一柱。两个胶带卷（外径 18.4 / 14.8 cm）加立柱放在那张边桌上，
s5 的手臂扫掠 10 组位姿里 8 组直接判 clearance 不过。减成一环一柱，clearance 一次通过。
物件数量是 s5 通过率的一阶变量，比位置更重要。

[general] 挂钩任务：缩放救不了你，看比值
一根钩臂的**粗细和高度是一起缩放的**。所以每个挂架资产只给你一个固定比值 r = 臂高 / 臂径，
与缩放无关。要挂上去，同时得满足：

    臂径 <= 孔径 - 2 x 余量        （穿得过去）
    臂高 >= 把手离杯底的高度 + 悬空 （挂上去之后杯底离开桌面）

两式相除，这个配对能不能成立只取决于

    r >= (把手高 + 悬空) / (孔径 - 2 x 余量)

12-13 HK-1 实测：单钩 akwlam 的 r = 12.7 / 1.9 = 6.7。
  mug yxaapv   需要 (6.12 + 2.5) / (2.92 - 0.8) = 4.1  -> 成立
  cup rypdvd   需要 (6.13 + 2.5) / (1.50 - 0.8) = 12.3 -> 不成立，任何缩放都不行
把钩子缩细到能穿过 rypdvd 的小孔，它同时也矮到杯底还在桌面以下。
**先算这个比值，再去试缩放。**

[general] 挂钩任务：杯子得先抓得起来
HK-1 卡了一轮在 s1b，不在几何上：mug yxaapv 杯身 9.1 cm 超过夹爪 7 cm，只剩两种抓法，
两种都不过——

    顶抓杯沿 16 mm：下垂 43 mm、滑 16.6 mm、转 16 度（抓一个点，杯子绕着它摆）
    侧捏把手 16 mm：握得很稳（下垂 2.8、滑 3.7、转 4.0），但合爪时把杯子推开 18.8 mm（上限 10）

而孔径够大的杯子都是大杯子，杯身必然超过夹爪：孔大 <-> 杯大。这是这一类任务的真实矛盾，
不是参数没调好。选杯子时要同时看 `scout.get(...)['grasp_w_mm']` 和孔径，不能只看孔。

[general] 看着像环的，先问碰撞体
HK-1 重复了 ST-4 的教训，换了个身份：方案页点名的 mug ppdqbj，把手孔只在渲染网格上、
碰撞体是凸包。全库带把的杯子里，碰撞体真有通孔的只有 6 个。
`scout.through_holes` 直接读碰撞体，0.6 秒给答案；preflight 现在会替你问。

[general] 12-13 挂类任务的失败清单：先读这段，能省一天
这一天做 HK-1（马克杯挂杯架）没做成，下面每一条都是真金白银试出来的。做任何"把 A 挂到 B 上"
的 BMK 之前，按顺序过一遍。

**一、钩子不是孔。**
全库 6 个衣架，5 个的碰撞体里找不到通孔 —— 因为衣架的钩是一个开口的 C 形，不是闭合的洞。
`scout.through_holes` 找的是"被材料围起来的背景连通域"，开口钩永远找不到。
所以"挂"其实是两种完全不同的机制，模板不能混用：
    穿孔式（杯把套上横臂、环套立柱）  -> fine_hang_on / fine_ring_on，判据看孔与臂的包围
    搭钩式（衣架搭晾衣杆、包挂挂钩）  -> 还没有模板，需要判"开口钩从上方骑住杆且物体悬空"
开工前先用 `scout.get_hang(path)['holes']` 问一句：空的就说明这是搭钩式，别往穿孔模板上套。

**二、孔大的物体，必然抓不住。**
G2 的夹爪只有 7 cm。孔够大的杯子杯身都在 9 cm 以上，于是 `antipodal_grasps` 只能在杯把上
找到抓取点 —— 而杯把正是横臂要穿过去的地方。实测 yxaapv 原尺寸 18 个抓取点，**没有一个**
离孔超过 3 cm。全库 7 个有真通孔的杯子，原尺寸下全军覆没。
解法是把物体缩小到杯身能被整握（yxaapv x0.8 杯身 7.3 cm，才出现 60 mm 的杯身抓取）。
选物体时必须同时看 `grasp_w_mm` 和孔径，只看孔等于白选。

**三、臂的粗细和高度是一起缩放的。**
每个挂架资产只给你一个固定比值 r = 臂高 / 臂径，与缩放无关。配对成不成立，在试任何缩放
之前就由下式决定：
    r >= (把手离物体底的高度 + 要求悬空) / (孔径 - 2 x 余量)
实测 akwlam 的 r = 6.7：yxaapv 需要 4.1，成立；rypdvd 需要 12.3，怎么缩都不行 —— 把钩子
缩细到能穿过它的小孔，钩子同时也矮到物体底部还在桌面以下。

**四、s1b 的 close_push 闸会拦下物理上很好的抓取。**
侧捏杯把：下垂 1.29 mm、滑 1.04 mm、转 1.23 度（远好于 5 mm / 5 度的线），却因为合爪时
把杯子在桌面上推开 18.3 mm（默认上限 10）而判失败，于是 s4 直接跳过整个任务，报
`s1b grasp_hold failed for [...]`。
这个闸防的是"捏得太深把物体撞飞"，不是这种情况。项目里有 `physics: {grasp_push_mm: N}`
可以调，但只在握持本身确实很稳时才用，并把数字和理由写进 yaml 注释。

**五、posture 几乎从来不是真的原因。**
s5 报 `plan:posture` 时，把 `robot.posture: false` 打开重跑一次 —— 两次都露出底下真正的
`plan:ik`（place_in 够不着）。直接对着 posture 调姿态是浪费时间。

**六、扫位置治不了资产问题。**
HK-1 最后一版在整个可达区域扫了 16 组位姿，全部被 clearance / posture / reach 拒掉。
位置扫到第三组还在同一个理由上失败，就说明变量选错了 —— 该换资产或换尺度，不是换坐标。
（注意：我当时认为 clearance 的原因是杯身压进碗架栅格，但这一条**没有验证过**；
另一个同样可能的原因是夹爪自己撞上碗架。别把没验证的猜测当结论往下传。）

**七、两个踩过的工具坑。**
`bind.fixed.at` 里的 yaw 是**站位系**，不是世界系；世界角 = at 角 + stance 角。采样器的
提示语一度用错变量，报出来的角度就是你已经填的那个。
`scout.get(path, scale)` 的缩放是生效的；如果你看到尺寸没变，先怀疑自己的 shell 插值。

## [pour] 倒液：LIQ-1/2/3 这一轮实测到的不可达与失败（12-12 / 12-13）
- **源容器比接收口宽，就一定要从更高处倒。** 下降结束时源容器挂在距杯口 `r_lip` 处，它的身体伸到
  `r_lip + r_src`。这个值超过接收容器的 `r_in`，身体就骑在碗沿上：0.0451 + 0.0646 = 0.1097 m 的马克杯
  对 0.0845 m 的碗口，states 里 874 行接触、t = 21.4 s 就撞上、峰值 172 N、把碗推走 4.4 cm；同一个碗换
  0.0399 m 的玻璃杯（合计 0.085 m）只有 102 行、首次接触 t = 151 s、47 N，通过。治法是抬高不是加力：
  `clear` 从 0.02 提到 0.0608 m，下限是 `H·cos(descend) + 1 cm`。
- **只判下降的终态，不要判整个倾倒过程。** 我把碗沿约束套到每一个倾角、再除以逐渐衰减的 standoff，
  `pre_up` 直接涨到 0.973 m（LIQ-1）和 0.576 m（LIQ-3）—— 都是够不着的计划。而实测记录说中间角度根本
  不碰任何东西（LIQ-3 全程首次接触在 t = 151 s）。扫掠体式的保守建模在这里是纯粹的自伤。
- **预倒位的退让要同时让开两个身体**：`pre_back + r_lip - r_src - r_dst`。LIQ-2 这个量是 -0.0218 m，
  还没开始倾倒，杯子就已经停在碗沿上了。
- **预倒位要从碗口上方落下去。** 规划器的 clearance 扫描只认静态场景（SceneCloud），摆上去的接收容器
  对 carry / approach 扫描是不可见的；径向或直线进入会让源容器在碗沿以下穿过接收容器。
- **接收容器被推走，九成是手臂不是水流。** 先数 states.jsonl 里的物体-物体接触行（首次时刻 + 峰值力），
  再去动流体参数。
- **容量和判据**：源腔体体积必须小于接收腔体，判据圆柱要留地板 2 cm / 杯沿 1 cm 的 pad，否则静止的水会
  被读成洒了。
- **traj_reuse 不是嫌疑人**：它只存抓取候选和 `q_pre`/`q_grasp`，倒的那段每次都重新规划。倒液撞上了，
  不要去查复用。
- 源容器足迹接近 0.088 m 就已经贴着夹爪极限（见 [grasp]），这种 BMK 只能走沿口捏取，天然不稳。

## [general] 几何问题要在派仿真之前判掉
三个倒液 BMK、九个 layout，accept 轮次一共烧了约 37 小时，其中约 30 小时是返工 —— 每一次返工都是在
一个静态几何就能否掉的计划上跑满仿真。一个失败 episode 会跑满 `t_max`（14400 步，350–520 s），一个
layout 大约 6 个 episode。所以：计划改完先用静态几何判一遍（倒液分支的 `bmkgen.plan_check` 在 s6 之后自动跑，
accept 不会派已经被判死的 layout），它一秒钟回答的问题，仿真要用小时。

[general] s5 说 reach，几乎不是"太高了"
挂类 BMK 反复被 s5 以 `reach` 拒掉，很容易以为是挂臂超出了机器人的工作高度。不是。
读 s3 预先算好的可达图（`robot_card.json` 里 `reach.<arm>.grid` 指向的 `reach_<arm>.npz`，
frame = base_link，键 `top_ok` / `side_ok`，加上 `base_height`）：

    离地高度   桌面以上   top 可达格点   side 可达格点
     0.80 m     0.8 cm       831           1101
     0.96 m    16.8 cm       725           1110
     1.00 m    20.8 cm       686           1111
     1.16 m    36.8 cm       483           1108

俯抓从 831 缓慢降到 483，侧向接近**完全不衰减**。G2 在桌面以上 20 cm 处有一千多个可达点。
所以 `reach` 被拒时，要查的是那个点的 (fwd, lat) 和接近方向，不是高度 —— 换个朝向比
把支架改矮有用得多。

顺带一提：这张图是整个库通用的（同一台 G2），`provided` 机器人卡不会自己重算，
`reach.right.grid` 指向的是另一个工程算好的那份。想看就直接 np.load 它，几秒钟的事，
比起用 `kin.reachable` 一个点一个点问快得多（而且后者要的是链基座系，容易传错）。

[general] 挂架选型：先卡占地，再谈几何
HK-4 第一轮 9 组布局里有 5 组死在 `hook ... is not fully on the surface` —— 晾衣架缩放后
仍有 36.7 cm 宽，而桌面只有 0.48 x 0.76 m，还要放下一只 25.6 cm 的凉鞋。
几何筛选（臂径 / 臂高 / 伸出长度）必须同时带上 `scout.get(p, s)['size'][:2]` 的占地上限，
否则筛出来的"可行配对"会在 s5 里被桌子大小一个个否掉，而那是最贵的否法。

[general] s5 的拒绝理由一直被截断在 " on " —— 修了
`s5_layout.py` 把 SampleError 变成统计用的 key 时写的是 `str(e).split(" on ")[0]`。
摆放类的报错几乎全都含 " on "（"is not fully **on** S03"、"套不上去 **on** the arm"），
于是采样器精心写的那半句建议——恰恰是告诉作者该改什么的那半句——被整句丢掉。
12-13 之前一整天都在对着 `'sample: hang: mug at (0.07, 2.1) is not fully'` 这种半句猜。
现在改成按 " for " 切、保留 240 字符。**自己写 SampleError 时也别依赖它能显示全。**

配套改了 `cap_tasks._s_hang` 的摆放报错：现在会一并报出物体的实际 footprint、
**活动**自由区域的范围和面积。注意 `w.free_region(src, removed)` 和 `scene_meta.json` 里的
`free_polygon` **不是一回事**（S03 实测 2.537 vs 2.592 m2）—— 拿 scene_meta 算出来的"能放下"
到了 s5 里仍可能放不下，差的那几百平方厘米足够卡死一个固定位姿。

[general] 固定位姿是挂类任务的枷锁
ST-4 用 `bind.fixed.at` 写死位置是对的：它只有一个环一根柱，手动扫几组就中。
挂类任务不行 —— 采样器会按挂臂方向反算物体必须的 yaw，yaw 一变，一只 25.6 cm 的凉鞋
旋转后的 footprint 跟着变，原来的位置就放不下了，于是陷入"改 yaw -> 位置不行 -> 改位置 ->
yaw 又变"的循环。12-13 为此白跑了十几组。
**挂类任务应该只固定挂架，让 s5 自己采样被挂物体的位置。**

## [general] 搭桥 / 跨接类：凸包会把"镂空的架子"变成"实心的条"

12-13 ST-3 L3 的教训，和「看着像环的，先问碰撞体」正好相反——那条讲的是渲染网格上有洞、碰撞体没有；
这条讲的是**可见材料没有、碰撞体有**。

keycap_swap_fixture（scale 0.66，19.07 × 5.41 × 5.68 cm）看着是个**开口的托架**。判据说它
`touching(pier_near)` 且 `touching(pier_far)`，s8 预言机 1/1、s9 通过、验收通过。但回放最后一帧里，
它**整个坐在右边那个墩子上**，和左墩之间肉眼可见一道缝。

原因：`keep_colliders: true` 走 convexHull，而这个托架的凸包体积是外接盒的 48.5%——
把开口全填平，成了一根贯穿 19 cm 的实心条。于是物理上它确实同时碰到两个墩子，视觉上它只压着一个。
**智能体看到的和判据算的不是同一个物体。**

怎么避免（跨接、搭桥、横跨两点的任务都适用）：
1. 选横梁时别只看 `scout.get(...).size`，那是外接盒。拿可见网格算一次**凸包体积 / 外接盒体积**：
   低于约 70% 就说明它是镂空件，凸包会替你"补料"，别用。实心长方条这个比值接近 100%。
2. `touching` 这类接触判据建立在碰撞体上，对镂空件天然不可信。要么换实心件，要么给这个资产
   指定非凸的碰撞近似。
3. 验收通过不等于视觉成立。跨接类任务**必须看回放最后一帧**：横梁两端是不是真的各压住一个墩子。
   这一条光靠判据和 1/1 的参考解查不出来。

## [general] 搭桥 / 跨接：先量宽度，夹爪握不住的横杆静态指标全过也没用
G2 夹爪抓 19 cm 长的横杆，宽度有硬门槛，实测坎在 2.11 cm 和 4.00 cm 之间：
  - 2.11 cm（robodojo_chocolate_bar_00004）：preflight 0 problem，预言机
    tags=['lost:grasp_1','dropped_in_transit']，抓到了在搬运途中脱手——
    细长杆在窄夹口里一转就滑出去。
  - 4.00 cm（benchmark_box_003）、4.74 cm（building_blocks_022）：都通过。
另外两条同样只能靠实测：
  - 资产自带的 shape 标签不可信。sft_pen_001 标 cylindrical 确是圆筒（架上去会滚），
    benchmark_snack_246 标 cylindrical 其实是方火腿块。要判会不会滚，量中段截面的
    面积 / 外接矩形：方条约 100%，圆柱约 78.5%（pi/4）。
  - 底面拱起会让接触变成一条线。雀巢六连包（robodojo_tissue_00001）拱 2.6 mm，
    墩线下平带 0.0 mm，放上去会摇；preflight 的 _bridge_check 要求 >= 8 mm 平带，
    这条比自己写的最低 2 mm 内的采样点覆盖接触点严，直接用 preflight 筛更快。
资产在流水线坐标系里可能是竖着的（scout.get 的 size[2] 最大），模板按
max(size_x, size_y) 取长度，会把一根 19 cm 的杆看成 5 cm。筛选时别先把三维排序。
