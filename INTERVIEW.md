# DriveVLA-World 面试手册（中文）

> 原则：**手册中每一条结论都能对应到仓库里的代码、配置或实验制品**。引用位置一律给出文件路径。凡是没有真实实验制品支撑的数字，一律不写；只有系统能力描述。

---

## 一、60 秒项目介绍

DriveVLA-World 是一个相机-only 的 BEV 世界模型 + 语言条件轨迹策略的紧凑研究工作台，跑在 6GB 显存的 GTX 1660 Ti 上。输入 3 帧历史 × 6 路环视相机和一条受控指令，输出多 horizon 的 BEV 语义 occupancy（世界模型部分）和 6 个 ego 系未来 waypoint（VLA 部分）。这个项目最有价值的不是模型本身，而是**证据协议**：原生数据自动生成的指令会被标记为 `trajectory_heuristic`，其 adherence 标签被中性化并 mask 掉，杜绝"自证恒真"的假监督；train/val/test 按 scene 隔离（seed 17，0.8/0.1/0.1），checkpoint 绑定清单哈希；所有指标带分子、分母、来源标签和哈希，没有真实数据时写 `acceptance_incomplete` 而不是编造数字。配套一个只读 FastAPI + Vue 回放工作台，强制区分 Synthetic / fake-native fixture / nuScenes-mini 三种来源。

## 二、3 分钟项目介绍

**动机**：秋招准备期我想做一个"世界模型 × VLA"的小而完整的自动驾驶项目，但 6GB 显存约束决定了它必须轻量；同时我观察到很多个人项目在指标上"自我美化"（比如用模型自己生成的指令算 adherence，标签恒为 1），所以我把工程重心放在**实验可信度**上。

**模型侧**（`src/drive_vla_world/models/`）：
1. 每帧 6 路图像过共享 backbone（feature_channels 可配，默认 GTX 档 4~32），1×1 卷积输出类别深度分布；
2. Lift-Splat：按相机内外参把每个像素特征沿深度分布"抛"到 ego 系 voxel，再 splat 到 BEV 网格（`lift_splat.py`）；
3. 历史 BEV 用 SE(3) ego-motion warp 对齐到当前帧（`warp.py`/`network.py:warp_bevs_to_current`），再进 ConvGRU 得到带时序记忆的特征；
4. 两个头：Occupancy 头输出 [B, 4 horizon, cls, h, w]（focal+Dice，未来 horizon 按 decay 加权）；Waypoint 头把指令 embedding 经 FiLM 调制 BEV 特征后池化解码 [B, 6, 2]。

**协议侧**（这是项目差异化卖点）：
- scene 级防泄漏：`splits.py` 只 shuffle scene，样本 split 继承 scene；清单哈希进了 checkpoint（`checkpoints.py: manifest_hash`），评测前重建并校验哈希，防篡改；
- 训练/评测清单分离：`evaluate --split val|test` 从训练写入的清单恢复 scene 划分，命中训练 scene 直接报错；val 为空时输出 `acceptance_incomplete`，绝不回退训练集；
- 指标诚实：`instruction_consistency_rate` 是"用预测 waypoint 反推行为再和指令比对"的一致率，报告里明示它不是导航成功率；
- 全链路制品：`evaluation.json`（每个指标带分子/分母/来源/哈希）、`failure_records.json`、`replay/index.json`（六相机引用、BEV PNG、waypoint、局部指标）。

**结果呈现**：四组消融（full / no-temporal / no-language / no-world-loss）同协议同种子同评测集；6GB 训练档 batch=1 + AMP + 梯度累积 4，OOM 按固定阶梯降级并写 `oom_ladder.json`；本地 `Start/Stop/Verify` 脚本一键验证（全量测试 → 前端 Vitest → 构建 → start/health/stop smoke → wheel + CLI smoke）。

## 三、World Model 与 VLA 的边界及联合方式

- **世界模型职责**：回答"如果车继续这样开，周围空间接下来会变成什么样"——预测未来 BEV occupancy，监督来自标注/lidar 投影，与语言无关。
- **VLA 职责**：回答"给定指令，接下来怎么开"——输出 waypoint 轨迹。
- **联合点**（`network.py`）：语言不是输入到世界模型里，而是在特征层融合——指令经 `InstructionEncoder`（词表 4 个 token，Embedding+GRU）变成向量，和 ego 速度向量拼接后经 FiLM 生成 (scale, shift) 调制 ConvGRU 输出的 BEV 特征，waypoint 头在调制后的特征上解码。这样语言通过特征调制影响轨迹，但不污染 occupancy 预测本身——这也让 no-language 消融只掉 waypoint 能力、不掉 occupancy 能力，消融归因干净。

## 四、完整 tensor shape 流程（默认档 256×448、BEV 100×100、16 depth bins、T=3、B=1）

1. 输入图像：`[B,T,6,3,256,448]`
2. reshape 成 `[B*T*6,3,256,448]` 过 backbone → `[B*T*6, C, 16, 28]`（C=feature_channels；backbone 下采样 16 倍）
3. 深度头 1×1 卷积 → logits `[B*T*6, 16, 16, 28]`
4. Lift：外参+内参把每个 (u,v,depth-bin) 反投影成 ego 系 3D 点；Splat：按 BEV 网格 scatter-add → `[B*T, C, 100, 100]`
5. ego-motion warp：`[B,T,C,100,100]` 每帧用 `T_prev->T_now` 的 SE(3) 平移采样对齐 → 同形状
6. ConvGRU：`[B,T,C,100,100]` → 取最后 hidden `[B,C,100,100]`
7. FiLM 调制：condition = 语言向量⊕ego 速度 → scale/shift `[B,2C]`
8. Occupancy 头 3×3 + 1×1：`[B, 4horizon*4cls, 100,100]` → view `[B,4,4,100,100]`
9. Waypoint 头：GAP → `[B,C]` → MLP → `[B,12]` → `[B,6,2]`
10. 深度监督目标由 lidar 点投影：`[B,T,6,16,16,28]` 里每像素一个 bin（`project_lidar_depth`）

## 五、相机标定、SE(3)、Lift-Splat、深度监督

- **标定**：nuScenes 的 `calibrated_sensor` 给 camera→ego 外参 + 内参 K；图像 resize 后内参要按缩放比例更新（`geometry/augmentation.py:update_intrinsics`，sx 作用在 fx,cx 上，sy 作用在 fy,cy 上）。这是面试常考点：**裁剪/缩放后焦距和主点都乘缩放因子**。
- **SE(3)**：4×4 刚体变换，左上 3×3 是旋转（正交、det=+1），底行 [0,0,0,1]。代码里 `domain.py` 对每个 batch 做：旋转正交性（R^T R ≈ I）、det≈+1、底行校验；`transforms.py:invert_se3` 用解析式求逆（R^T, -R^T t），不用 `torch.inverse`。
- **Lift-Splat**（`lift_splat.py`）：Lift = 每个像素按 D 个深度 bin 生成 D 个 3D 点（外积：feature × depth 概率）；Splat = 把带特征的 3D 点按 BEV 索引 scatter-add。关键工程点：投影用相机到**当前帧 ego** 的复合变换（camera→sensor ego→world→lidar 参考系），代码里组合了 `camera_to_sensor_ego`、`ego_pose`、`lidar_ego_to_world` 三个 SE(3)。
- **深度监督**：lidar 点云（x,y,z + 强度的 5 列 canonical bin）投影到各相机特征分辨率网格，落在图像内且深度在 [near, far] 内的点给正标签，其余 mask 掉；loss 是 mask 内的交叉熵（`losses.py`）。默认 16 bins / [0,80]m，即每 bin 5m——这是 6GB 显存下的妥协，面试可主动讲这个 trade-off。

## 六、ego-motion warp、ConvGRU、未来 occupancy

- **ego-motion warp**（`warp.py`）：把 t-1 时刻的 BEV 用两帧 ego 位姿的相对变换平移到当前帧坐标系。实现上是"网格平移采样"：BEV 网格对应物理米数（x/y_bound），相对位移换算成网格偏移后用 `grid_sample` 采样。注意符号约定：BEV 索引 0 从 bound 下界开始，正 x 位移把占用格子向"前"移（`warp.py` 注释明确了这个约定，并有专门单测锁定符号）。
- **ConvGRU**（`temporal.py`）：门控是 input⊕hidden 过 3×3 卷积输出 2C 个通道（update/reset gate），候选状态再过 3×3 卷积；hidden `[B,C,100,100]` 逐帧滚动。选 ConvGRU 而不是 ViT 时序，是 6GB 显存下参数量/显存/时序能力的折中。
- **未来 occupancy**：Occupancy 头一次输出 4 个 horizon；训练时 horizon i 的损失乘 `future_decay^i`（越远权重越低），分母做归一化；评测单独报告 `occupancy_miou/current`、`/future_1..3`、`/future`（聚合）。

## 七、语言编码、waypoint 解码、多任务损失

- **语言**：受控词表只有 `go straight / turn left / turn right / slow down`（`instructions.py:derive_instruction` 用终点航向 ±0.2rad 和减速度阈值 2.0 m/s 从未来轨迹推导）。Embedding+GRU。为什么不用 LLM：6GB 显存 + 受控指令足以支撑"语言→行为"的结构性实验；引入大语言模型只会让消融不可控。
- **waypoint 解码**：FiLM 调制后的 BEV 特征全局池化 → MLP → 6 个 (x,y)，Smooth-L1（只对 mask 内的目标点计损失）。
- **多任务损失**（`losses.py`）：occupancy = focal(γ=2) + Dice（每个 horizon 单独算再 decay 加权）；depth = mask 内 CE；waypoints = Smooth-L1。总损失按 YAML `loss_weights` 线性加权。no-world-loss 消融就是把 occupancy/depth 权重置 0，只训练 waypoint 通路。
- **关键设计**：`compute_losses` 显式记录每个分量的 valid count（`valid_counts`），诚实日志——比如 depth 监督只覆盖 lidar 命中的少数像素，分母小，直接平均会误导。

## 八、指标的含义与局限（必须主动讲）

| 指标 | 含义 | 局限 |
| --- | --- | --- |
| `occupancy_miou` | 各类 IoU 的宏平均（按证据分母平均） | 类不平衡下宏平均会掩盖小类差；空旷场景 IoU 虚高 |
| `dynamic_iou/vehicle\|pedestrian` | 动态类别单独 IoU | mini 数据上动态目标像素极少，分母小、方差大 |
| `ade` / `fde` | 预测 waypoint 与真值的平均/终点 L2 | 是"模仿真值"的误差，不是安全指标；开环指标，无闭环交互 |
| `instruction_consistency_rate` | 把**预测** waypoint 用同一规则反推行为，与输入指令比对的一致率 | 只能证明"输出行为和指令字面一致"，不能证明成功导航；指令本身是从真值轨迹推导的，评价基准是"受控一致性" |
| `collision_proxy_rate` | waypoint 落进预测/真值 occupancy 的 vehicle/pedestrian 格子的比例 | BEV 格子重叠启发式，不是物理碰撞模型；占用预测错会连带污染该指标 |

**标签来源红线**（本项目的核心工程决策）：原生数据的指令和 adherence 标签如果都从同一条真值轨迹推导，adherence 恒为 1——这是"标签泄漏进监督"。修复：原生样本 `instruction_adherence_targets=0`（中性值）且 `instruction_adherence_mask=False`，损失函数不消费该字段；`nuscenes_dataset.py` 有注释说明，`test_fake_native_samples_never_yield_valid_always_one_adherence_labels` 做回归锁定。

## 九、四组消融的设计与分析

同协议：同一 scene 隔离 split（seed 17）、同一训练步数、同一 val 评测集、各自独立训练。

| 消融 | 改动 | 预期/解读 |
| --- | --- | --- |
| full | 完整模型 | 基准 |
| no-temporal | 关闭 ConvGRU 时序记忆（`temporal_enabled=False`） | 若 occupancy/current 不掉而 future_* 掉得多，说明时序记忆主要贡献预测未来 |
| no-language | 关闭指令通路（`language_enabled=False`） | waypoint 能力应下降（FiLM 失去条件），occupancy 不应变（语言不进世界模型通路）——这是结构正确性的交叉验证 |
| no-world-loss | occupancy/depth 损失权重 0 | waypoint 退化 → 证明"预测世界"对"规划轨迹"的表征有帮助；若不退化，说明 waypoint 只靠指令/速度捷径也能做对，需要警惕 |

解读纪律：所有结论必须基于各消融 run 目录里的 `evaluation.json`（带分母和哈希）；没有制品的结论不上简历、不进面试。

## 十、6GB GPU 优化与 OOM 降级

- **显存三板斧**：batch size 1 + 梯度累积 4（等效 batch 4）；AMP（fp16 autocast + GradScaler，仅 CUDA 生效，CPU 测试自动回退 fp32）；分辨率/BEV 由 YAML 控制（默认 256×448 / 100×100 / 16 bins）。
- **冻结策略**：`freeze_backbone_epochs: 1`，第一个 epoch 只训头，省激活反向的显存与时间。
- **OOM 阶梯**（`cli.py:OOM_LADDER`，固定顺序）：256×448/100×100 → 192×320/80×80 → 128×224/64×64（BEV 分辨率固定 0.5m，缩格子数）。每次尝试独立成 run，失败保留 `metrics.json`（含 `oom: true`），降级决策写入 `oom_ladder.json` 供审计——**不静默降级**。
- **确定性**：CUDA 路径强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms`；若 CUDA 已被无该配置地初始化，Trainer 直接报错而不是静默非确定。

## 十一、scene 级防泄漏、标签来源、证据哈希

- **防泄漏**：`splits.py:split_scenes` 只对 scene token shuffle（`random.Random(seed)`，可复现）；样本 split 从 scene 继承；`SplitManifest.from_dict` 重建时校验记录哈希 vs 重算哈希（防篡改），并从 index 重建逐样本映射。
- **清单绑定**：Trainer 把 eligible manifest 写盘并 sha256 → `save_checkpoint(manifest_hash=...)`；`Evaluator.from_checkpoint` 校验 checkpoint 的 manifest_hash 与评测清单哈希一致，不一致直接拒绝。
- **样本级证据**：每个样本有 `content_hash`（覆盖图像、标定、时间戳、全部标签与 mask、来源标记的 sha256），fake-native 测试锁定其存在。
- **评测侧隔离**：`evaluate` 从训练 run 的 manifest 恢复 scene 划分 → 逐样本检查 `scene_token` 不在训练 scene 集合，命中即抛错；split 级别用 `scene_isolation` 字段写进 `evaluation.json`。

## 十二、典型失败案例与后续改进

1. **恒真 adherence 标签**（已修复）：`nuscenes_dataset.py` 原实现 `derive_instruction(wp,...)==instruction` 与自身比较，恒 1 且 mask=True。修复 + fake-native 回归测试。讲法：先讲危害（监督信号被污染、评测虚高），再讲检测（review 时注意到标签由同一函数生成），再讲修复（中性值+mask+provenance 标记）。
2. **val 为空回退训练集评测**（已修复）：原 `_run_native_ablations` 在 val 空时 `eval_dataset = train_dataset`。修复为 `acceptance_incomplete` 记录 + 测试锁定。
3. **YAML 配置不生效**（已修复）：原生路径硬编码 16×16 模型档，YAML 里的分辨率/设备被忽略。修复为 `_model_config_from_request` 全量从 YAML 构建，无隐藏默认。
4. **改进路线**：BEV 用真值 occupancy 之外加入自监督一致性；instruction_consistency 升级为分行为的混淆矩阵；接闭环模拟（nuScenes planner 指标）；动态类别小样本问题用 focal/类权重已有但可加 copy-paste 增强；把 6GB 档的深度 bins 从 16 提到 32 验证深度量化对 ADE 的敏感性。

---

## 十三、技术追问 30+（含参考回答）

**模型与几何**

1. **Q: Lift-Splat 的 "Lift" 和 "Splat" 分别在做什么？**
   A: Lift 把 2D 像素特征沿深度轴外积成 D 个 3D 锥形点（每点带深度概率加权的特征）；Splat 把这些点用相机→ego 的 SE(3) 变换投到 BEV 网格，scatter-add 累积特征。我们的深度分布是显式监督的（lidar 投影标签），不是纯 softmax 无监督。

2. **Q: 为什么深度用分类 bin 而不是回归一个标量？**
   A: 多模态歧义——一个像素可能对应多个合理深度（遮挡边缘），分类分布能表达多峰；回归会被拉向均值。代价是深度分辨率受 bin 数限制（16 bins×5m 较粗，是显存妥协）。

3. **Q: 相机外参是 camera→ego，但图像 resize 过了，投影要注意什么？**
   A: 内参要同步更新：fx' = fx·sx, fy' = fy·sy, cx' = cx·sx, cy' = cy·sy（我们 resize 不裁剪，主点直接乘缩放）。特征图分辨率再缩时同理。`update_intrinsics` 有单测。

4. **Q: 你的 ego-motion warp 为什么只用平移？旋转呢？**
   A: 实现上 warp 是把历史 BEV 特征按相对位姿变换到当前帧 ego 系。连续两帧间旋转小（mini 数据 ~2Hz、0.5s 间隔），当前实现以网格平移为主；旋转需要 rotatory grid_sample 或 polar BEV，是已知简化，面试可主动承认并给出改进方向（SE(3) 全变换的 grid_sample 或 feature-level attention 对齐）。

5. **Q: ConvGRU 相比直接堆 3 帧 CNN concat 的优势？**
   A: 门控能选择性地保留/遗忘跨帧信息，支持变长时序、参数量 O(C²) 而非随帧数线性增长；且 hidden 状态天然是"记忆"，符合世界模型"状态+新观测→新状态"的形式。

6. **Q: occupancy 输出 4 个 horizon 是怎么一起训练的？**
   A: 每 horizon 独立算 focal+Dice，权重 future_decay^h（0 号 horizon 是"当前帧重建"，权重 1），除以权重和归一化。这防止远期 horizon 因为更难而梯度失衡。

7. **Q: waypoint 为什么用 Smooth-L1 而不是 L2？**
   A: 轨迹偶尔有明显偏差样本（遮挡、急转弯），L2 对大误差平方放大梯度，Smooth-L1 在 |e|>1 时退化为线性，更稳。

8. **Q: 指令只有 4 个 token，语言会不会是摆设？**
   A: 结构上语言通过 FiLM 调制 waypoint 通路，no-language 消融可以验证其贡献；它确实是受控实验用的"最小语言接口"，不是开放语言理解。我主动承认这个边界，并把"开放指令"列为未来工作。

9. **Q: 为什么 BEV 网格选 ±25m / 0.5m？**
   A: nuScenes 前向雷达/相机有效范围约 ±50m，但 6GB 显存下 100×100 是特征图和 occupancy 头的平衡点；waypoint horizon ~3s、车速 <10m/s，关注范围 ±25m 足够覆盖轨迹可达域。

10. **Q: 深度监督里 lidar 命中率很低（sparse mask），怎么处理？**
    A: loss 只在 mask 内算 CE（`valid.sum()` 记录分母），mask 外不回传梯度；不 hit 的像素由 occupancy 通路间接约束。面试强调"诚实日志"：valid count 入 metrics，防止 sparse 监督被平均掩盖。

**协议与可信度**

11. **Q: 你说的"自证恒真标签"具体是什么问题？**
    A: 原实现里指令文本和 adherence 标签都由 `derive_instruction(waypoints)` 生成，标签=（同一函数同一输入的比较），恒为 1 且 mask=True——监督信号零信息还进了统计。这属于标签生成与评价基准同源的泄漏。

12. **Q: 修复方案为什么是"中性值+mask=False"而不是直接删掉字段？**
    A: 字段保留是为了 schema 稳定和可审计：mask=False 明确表达"该标签存在但被禁止计入监督"，中性值 0 让任何误用（比如有人忽略 mask）在统计上显形；同时加 `instruction_provenance=trajectory_heuristic` 让来源在整个数据链路（样本→collate→manifest→工作台）可见。

13. **Q: train/val/test 为什么必须 scene 级隔离？**
    A: nuScenes 同一 scene 是连续帧，相邻帧图像高度相关；若按 sample 随机切，val 样本的"前 1 秒"就在训练集里，等效于背答案。scene 级隔离后 val/test 的场景从未在训练中出现。

14. **Q: checkpoint 为什么要绑定清单哈希？**
    A: 保证"这份权重只能配这份评测集"：checkpoint 里存 manifest_hash，评测时重算评测清单 sha256 并比对，不一致拒绝加载。防止"换了个更漂亮的评测集但复用旧权重"这种无意识造假。

15. **Q: evaluate 怎么保证不回用训练样本？**
    A: 从训练 run 的 eligible manifest 里恢复 split manifest（哈希校验），用 `--split val|test` 构建评测集；逐样本检查 scene_token ∉ train_scenes；val 为空时输出 `acceptance_incomplete` 而不是回退。测试 `test_nuscenes_mini_cli_refuses_train_split_evaluation_when_val_is_empty` 锁定。

16. **Q: collision_proxy_rate 为何叫 "proxy"？**
    A: 它衡量预测 waypoint 落入 vehicle/pedestrian BEV 格子的比例，只是碰撞的几何代理：格子粒度 0.5m、占用预测本身有误差、无车体尺寸/接触物理。报告里同时给 predicted/target 两个版本帮助诊断误差来源。

17. **Q: 指标都带 numerator/denominator 有什么好处？**
    A: 聚合可复现——多 run 合并时用分子分母加权而不是平均的平方错误；分母为 0 时输出 None 而不是编一个数；审计时能看出"这个 0.9 是 9/10 还是 0.9/1"。

18. **Q: 工作台为什么强调区分 Synthetic / fake-native fixture / nuScenes-mini？**
    A: 混报来源是个人项目常见病：拿合成 demo 数字冒充真实数据结果。我们在制品（source_label）、API（source_label 字段）、UI（badge 颜色+文案）三层强制标注；UI 的 MetricTable 测试明确断言 synthetic 指标不会出现 nuScenes 字样。

19. **Q: OOM 降级为什么不自动调到"刚好不爆"的分辨率？**
    A: 自动搜索引入不可复现性；固定阶梯让"用了哪个档"成为证据的一部分（oom_ladder.json 记录每次尝试的档位与结果），复现实验时直接指定档位。

20. **Q: 确定性训练做了什么？为什么 CPU smoke 反而最容易复现？**
    A: 种子化 python/numpy/torch；CUDA 路径强制 CUBLAS_WORKSPACE_CONFIG + deterministic algorithms + cudnn 关 benchmark。smoke 路径刻意用 CPU，因为部分 CUDA kernel（如 grid_sample backward）即使 deterministic 下也难跨机器位级一致。

**工程与交付**

21. **Q: 工作台 API 的安全边界？**
    A: 只读；experiment id 必须匹配 `^[a-zA-Z0-9_-]{1,64}$`；所有路径经 `resolve_under_root`（resolve 符号链接后必须仍在 artifact/data root 内）；JSON ≤2MB、PNG ≤4MB（还验 PNG magic）、trace ≤2000 事件；SSE 保证恰好一个 terminal result 事件。路径遍历返回 422，越权读取 404/422。

22. **Q: Stop 脚本怎么避免误杀进程？**
    A: PID 文件记录 role/port/instance_id/executable 绝对路径/UTC 启动时间；Stop 时逐字段匹配（路径不区分大小写但必须全等、启动时间精确相等），任何字段不匹配就拒绝终止并保留 PID 文件。

23. **Q: 前后端怎么部署成单进程？**
    A: `api.py` 里 `_ApiPrefixedStaticApp` 把 `/api/*` 重写到 FastAPI，其余路径交给 StaticFiles 服务 `frontend/dist`；uvicorn 起 `drive_vla_world.api:asgi` 一个进程搞定，端口 8420。

24. **Q: 测试体系怎么分层？**
    A: 单元（几何/数据契约/损失/指标）→ 数据集成（fake-native root 构建真实表格链路）→ CLI 协议测试（多场景 fixture 走完整 train→evaluate / ablate）→ API 安全测试（traversal/超限/SSE）→ 前端 Vitest（组件 + 来源标注纪律）→ Verify 脚本端到端（测试+构建+start/health/stop+wheel+CLI smoke）。共 ~190 项断言。

25. **Q: replay 制品协议里都有什么？**
    A: `replay/index.json`：schema 版本、source 标签、config 哈希、每样本的 scene/sample token、指令+provenance、六相机条目（合成样本存 artifact PNG；真实样本存 data-root 相对路径，不拷贝不提交）、预测/真值 waypoint、各 horizon BEV PNG、逐样本指标。上限 16 样本防止制品爆炸。

26. **Q: 真实相机的图像为什么不进 git？怎么回放？**
    A: 版权与体积（nuScenes 条款 + 每帧 ~MB 级）；回放时 API 用 `datasets/image` 端点按相对路径从本地 `DVW_DATA_ROOT` 读，同样有 containment 和大小上限。合成样本直接把 PNG 快照写进 replay 目录（体积可控）。

27. **Q: 如果给你的算力翻倍，最先改什么？**
    A: ① batch size 和分辨率提到 384×672/BEV 200×200；② 深度 bins 16→32；③ 时序加长到 8 帧并引入 BevFormer 式的时空 attention 替代 ConvGRU；④ 把消融从 2 步 bounded 升级到真实收敛曲线。

28. **Q: 这个项目和直接跑 nuScenes 官方 devkit 比有什么差异？**
    A: 零 devkit 依赖：自己实现了只读表格索引（`nuscenes_index.py`）并自带校验（token 唯一性、标定可逆、位姿有限性）；好处是依赖面小、每张表都可审计、测试可以构造 fake-native root 走完整链路。

29. **Q: 怎么防止"文档吹牛"？**
    A: 简历/README 的每个数字必须指向已提交的制品 JSON（哈希可验证）；没有制品只写能力描述。验收标准里明确：GitHub 页面可从零复现合成 smoke；真实实验只有配置了 NUSCENES_ROOT 才产生。

30. **Q: FiLM 是什么？为什么选它做语言融合？**
    A: Feature-wise Linear Modulation：条件向量经 MLP 生成 per-channel 的 scale/shift，对特征图做仿射调制。参数量小、梯度路径短、语言维度低（4 token）时足够表达；比 cross-attention 便宜得多，适配 6GB 档。

31. **Q: 你的 waypoint 是开环还是闭环？**
    A: 开环：模型一次性回归 6 个 waypoint，没有"执行-观测-重规划"回路。开环指标（ADE/FDE）好不等于闭环好（误差累积、分布漂移），这是要主动承认的局限，闭环需要模拟器。

32. **Q: BEV occupancy 的语义类别怎么定义的？**
    A: 4 类：drivable(0)/vehicle(1)/pedestrian(2)/void(3)，`semantics.py` 统一映射；原生标注按 category 名前缀（vehicle.*、human.pedestrian.*）映射，其余并入 void；drivable 来自地图 expansion 的 drivable_area 多边形栅格化。

33. **Q: 如果指令和轨迹真值矛盾（数据噪声），训练会怎样？**
    A: waypoint 监督来自轨迹真值，指令只是调制条件——矛盾样本会教模型"忽略这类指令"，等价于指令通路的标签噪声。当前协议不清洗这类样本；改进方向是指令-轨迹一致性过滤（训练前用 derive_instruction 反检，不一致样本降权或剔除，并记录进 exclusion_counts）。

34. **Q: 多任务损失的权重怎么调？**
    A: YAML `loss_weights` 显式配置（occupancy/depth/waypoints + future_decay），进 config 哈希——改权重就是新实验、新哈希，不能事后悄悄改。不搞自动调参，保持消融可解释。

35. **Q: 怎么看待"个人项目没有 SOTA 数字"这件事？**
    A: 我不追 SOTA，我追"每个数字可审计"。这份工作展示的是：发现问题（恒真标签）、修复（中性化+mask+provenance）、机制化（回归测试+协议约束）、可复现（哈希+清单+制品）。这套习惯比一个 leaderboard 名次更贴近真实工程。

---

## 十四、简历素材锚点（能力描述，无虚构数字）

- 设计并实现 camera-only BEV 世界模型 + 语言条件 waypoint 策略，含 Lift-Splat、SE(3) ego-motion warp、ConvGRU 时序与 FiLM 语言调制，适配 6GB 显存（batch1+AMP+梯度累积，固定 OOM 降级阶梯并留痕）。
- 修复监督可信度缺陷：将自动生成指令标记为 `trajectory_heuristic`、adherence 标签中性化并禁入监督，配套 fake-native 回归测试。
- 建立 scene 级防泄漏评测协议（seed 固定、清单哈希绑定 checkpoint、评测拒绝训练 scene、无 val 时 `acceptance_incomplete`）。
- 实现有界只读实验工作台（FastAPI 路径包含/大小上限/SSE 单终态 + Vue 六相机/BEV/轨迹/失败/trace 回放），全链路测试、构建、start/health/stop smoke 一键验证通过。
