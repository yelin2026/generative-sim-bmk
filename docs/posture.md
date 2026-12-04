# 类人姿态过滤（2026-12-04，分支 humanlike-posture）

用户看到参考解里机器人双臂高举、手在头顶交叉的姿态，问能否在仿真 BMK 验证时过滤掉"非人类、人类不可达"的姿态。
原来的规划器只检查硬约束：IK 收敛、关节离限位 0.05、手肘不进躯干（|y| ≥ 0.17）。现在 `bmkgen/posture.py` 在**躯干坐标系**（G2：body_link5，按规划用的腰部姿态；x 前、y 左、z 沿脊柱向上）里，用手臂关节的 FK 量出姿态，按 `rules.POSTURE_RULES[机器人]` 判定。

## 判据（G2 阈值）

| 判据 | 含义 | G2 阈值 |
|---|---|---|
| elbow_high | 手肘高于肩（link2）超过 阈值 + max(0, 手高于肩的高度) | 0.25 m |
| over_head | 腕 / 手高于肩超过阈值（约到眼睛）；该段运动的端点本身就在高处（高层货架）时放宽到 端点 + 0.10 | 0.30 m |
| behind | 腕 / 手在脊柱轴之后 | x < -0.15 m |
| cross | 手越过身体中线（右手 y > 阈值，左手镜像） | 0.20 m |
| elbow_flip | 手肘在肩–腕连线上方超过 0.10 m，且朝上偏内（与外侧水平方向夹角 > 120°） | 0.10 m / 120° |
| comfort | 上臂 / 前臂旋转 j3、j5 的舒适范围（硬件 ±3.07） | \|q\| ≤ 2.9 rad |
| jump | 轨迹相邻两点任一关节变化（IK 分支翻转） | 0.7 rad |

为什么不直接用"手肘不高于肩"：G2 的肩是侧挂的，俯抓时手肘本来就比 link2 高 0.1–0.3 m（已有参考解的中位数是 0.22 m）。照搬人的规则会拒掉 80% 的参考解，所以只拒离群值，也就是手放低、手肘却抬到头旁边的情况。

## 在哪里起作用

- **规划器**（`primitives.Arm` 和 `reach_check.HostPlanner` 同步改）：笛卡尔 march 的每一步、关节空间插值（approach / hover）的每一帧、抓取姿态本身，违反任何一条判据就淘汰这个 IK 分支，和关节限位的处理一样。分支排序 = 关节距离 + `POSTURE_BRANCH_W`（2.0）× 软惩罚（手肘更低、手在身前的分支排前面）。
- **s5**：因为姿态没有分支能走完时，plan_check 失败类型记为 `posture`（`rej` 里是 `plan:posture`）。verify_expand 还会对展开后的整条轨迹再查一遍（`kind: posture`，计入 `verify_expand:posture`）。
- **s8**：oracle_server 的 step 事件现在记录实际关节 `q`。s8 用仿真记录的关节轨迹再做一次同样的检查（旧日志没有 `q` 时改用 steps.json 的参考轨迹），结果写进 `<layout>_summary.json` 的 `posture`。accept 的 summary.txt 有一行 `posture: N of M checked layouts NON-HUMAN`，并逐个列出不合格的 layout。
- **开关**：环境变量 `BMKGEN_POSTURE=0` 全局关闭；项目里 `robot: {posture: false}` 关闭本项目，或者写成 `robot: {posture: {cross_m: 0.25, comfort: {}}}` 覆盖阈值。
- G1：规则表按机器人族分（目前只有 `g2`）。G1 要补 torso / link 名和自己的阈值，等 g1-wip 合入后再做。

## 离线统计（`tools/posture_stats.py`）

对象是所有已生成项目里每个 (项目, genie 任务) 最新一次 s8 实际执行的参考轨迹（steps.json），按最终阈值统计：

1042 arm trajectories (1014 reference solutions, 63 projects)

| criterion | rejected alone | rate |
|---|---:|---:|
| elbow_high | 28 | 2.7 % |
| over_head | 8 | 0.8 % |
| behind | 80 | 7.7 % |
| cross | 33 | 3.2 % |
| elbow_flip | 27 | 2.6 % |
| comfort | 74 | 7.1 % |
| jump | 22 | 2.1 % |
| **any** | 232 | 22.3 % |

worst segment (criterion, executor step): behind@lift_carry 35, cross@approach 31, behind@transit 21, comfort@down 19, comfort@descend 18, elbow_high@above 15, elbow_flip@lift_carry 15, behind@approach 15, comfort@release_retreat 13, elbow_high@lift_carry 13, comfort@lift_carry 11, jump@above 8

| project family | trajectories | rejected |
|---|---:|---:|
| kosmo_teahouse | 458 | 87 (19 %) |
| mk_a2 | 149 | 22 (15 %) |
| feas2_liquid | 114 | 41 (36 %) |
| feas3_fine | 110 | 19 (17 %) |
| cap_teahouse | 84 | 35 (42 %) |
| mk_store | 40 | 10 (25 %) |
| feas1_mobile | 24 | 1 (4 %) |
| feas4_deformable | 17 | 2 (12 %) |
| feas5_tearoom | 17 | 4 (24 %) |
| b5_give | 6 | 2 (33 %) |
| b5_art | 4 | 3 (75 %) |
| b5_dex | 4 | 0 (0 %) |
| b5_hri | 4 | 2 (50 %) |
| b5_per | 4 | 3 (75 %) |
| feas_pour | 4 | 0 (0 %) |
| b5_dfm | 2 | 0 (0 %) |
| fx_g2m | 1 | 1 (100 %) |

raw extremes per trajectory (percentiles 50/90/98/100):

- elbow_rel (max, percentiles 50/90/98/100): 0.16 / 0.23 / 0.25 / 0.26
- hand_up (max, percentiles 50/90/98/100): 0.12 / 0.24 / 0.30 / 0.46
- hand_x (min, percentiles 50/10/2/0): 0.06 / -0.10 / -0.29 / -0.51
- cross (max, percentiles 50/90/98/100): -0.14 / 0.15 / 0.21 / 0.30
- |q3| (max, percentiles 50/90/98/100): 1.81 / 2.62 / 2.96 / 3.02
- |q5| (max, percentiles 50/90/98/100): 1.57 / 2.64 / 2.95 / 3.02
- jump (max): 0.12 / 0.37 / 0.70 / 2.14

怎么读这些数：每条判据单独的拒绝率都在 1–8%，合计 22%。这是**旧参考解**的不合格率，不是新流程的产量损失：新流程里规划器会先换一个类人的分支，没有这样的分支时才拒掉布局（见下面的 accept 验证）。

各判据挑出来的典型姿态（火柴人图都看过）：
- behind / over_head：tote 抓取的 approach，手从身后 0.5 m 绕到头顶上方 0.16 m（手肘翻到另一侧，q4 从 -2.2 变到 +0.9，5 个关节各转 2–3 rad，像风车）；cap/b5 低台面 transit 时手到身侧后方 0.3 m。
- cross：kosmo approach 时右手横过腹前到左侧 0.25–0.30 m。
- elbow_high：kosmo / feas2 的 lift_carry，手肘抬到头旁边（高于肩 0.27 m），手在肩高以下。
- jump：kosmo / cap 的 above、down 段相邻两点关节跳 1.2–2.1 rad（IK 分支翻转）。

## 已知限制：tote 抓取（mk_a2_r5–r8 a2_grasp_tote）

容器内抓取要先悬停在 tote 上方 0.3 m。肘部正常的分支都在悬停这一步碰到 j7 限位；剩下能走通的只有肘部翻转、风车式 approach 的分支。打开姿态检查后，13 个已有 tote 布局在 genie expand 里全部变成 `posture`（关掉时其中 10 个可规划）。把 comfort、cross、behind 放宽后仍然规划不出来，所以问题出在规划器，阈值调不过来。要让这类任务出产量，需要改 approach：笛卡尔接近、更低的悬停高度，或者给腕部 yaw 留余量。在那之前，这类项目可以设 `robot.posture: false`，作为显式的已知例外。

## 验证

用 12-04 代码（dd503b6，s8/accept 路径修复见下）对两个已有项目的副本重跑 accept（独立 out 目录，从原项目的 s0–s4 拷贝），s5–s11 全部重跑：

| 项目 | 原 accept | 本次 | 姿态检查（s8 实录关节） |
|---|---|---|---|
| hl_mk_a2_sh2（货架抓取 ×2） | 6/6 | **6/6** | 6 个全合格 |
| hl_mk_a2_pl（收银台放置） | 2/3 | 1/3 | 3 个全合格 |
| hl_mk_a2_pl（货架放置） | 1/3 | 未保留 | — |

- 货架放置没进 s5 的原因是采样阶段 400/400 都是 `sample: no IRM stance within 0.74 m`，发生在 plan_check 之前。`BMKGEN_POSTURE=0` 时同样 80/80 失败，所以这是 12-02 以后 main 上采样代码的变化，和姿态过滤无关。
- 收银台放置用的是相同的布局：
  - L0：原参考解在 lift_carry / down 段违反 elbow_flip (+0.02) 和 comfort (|q5| 2.95)，所以这次换了一个分支，新分支检查合格。但它在 approach 段比原来低约 5 cm，仿真里挂在台面边上（关节误差停在 1.7 rad，没抓到）。规划器的 approach 场景间距检查（`APPROACH_AXIS_SCENE_CLEAR_M`）没有发现这个问题。这是已有的缺口，换分支后才暴露出来，需要后续修。
  - L1：原来就失败（never_grasped），这次结果一样。
  - L2：成功。
- 修复：最初 s8 在仿真机上做姿态检查时，robot_card / URDF 用的是工作站路径，检查报错后返回 ok，accept 的 "0 of N" 因此不可信。现在 s8 先用 ctx.local 转换路径，URDF 找不到时退回本机 genie_sim。accept summary 对 s8 没查成的 layout 会用同步回来的 server_log 在工作站上重查，只有真正查过的才算 checked。上表的数字是修复后重查的结果。
- 视频：`<out>/videos/index.html`（hl_mk_a2_sh2_g2m 2 段，hl_mk_a2_pl_g2m 3 段）。
