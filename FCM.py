"""
FCM 对照模型：删除专用加性 CO₂ 响应支路
==========================================

用途
----
该模型用于与原始 Full FCM 进行公平结构消融比较。

保留不变的内容
--------------
1. 输入形状仍为 [B, 3, 8, 90, 180]；
2. 三个变量仍分别进入三个 ResNet18；
3. CO₂仍通过第二个 ResNet 时序输入流进入 LSTM；
4. 最后一个时刻的 CO₂场仍通过 co2_proj 进入解码器；
5. LSTM、转置卷积解码器和全连接输出层均保持不变；
6. 输出形状仍为 [B, 90, 180]；
7. 数据读取、归一化、损失函数和训练流程无需因本模型而改变。

唯一结构变化
------------
删除原模型中的：

    self.co2_response = CO2ResponseModule()

以及前向传播中的：

    phys_response = self.co2_response(co2_map)
    output = output + phys_response

因此，本模型为：

    prediction = main_spatiotemporal_network_output

注意
----
该模型不是“无 CO₂ 模型”。CO₂信息仍通过：
1. conv_nets[1]；
2. co2_proj；
进入预测网络。

为了进行公平比较，应从头训练该模型，并使用与 Full FCM 完全相同的：
- 数据划分；
- 连续验证集与 purge；
- 随机种子；
- ResNet 初始化文件；
- 优化器；
- 学习率；
- batch size；
- epoch；
- early stopping；
- 损失函数。

不应直接加载 Full FCM checkpoint 作为本模型的最终对照结果。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torchvision


class Resnet18(nn.Module):
    """
    与原始 Full FCM 中的 Resnet18 完全一致。
    """

    def __init__(
        self,
        pretrained_path: str = "../resnet18-5c106cde.pth",
    ):
        super().__init__()

        # 保持原始构造顺序：
        # 先加载ImageNet权重，再将conv1替换为单通道卷积。
        self.resmodel = torchvision.models.resnet18(
            pretrained=False
        )

        pretrained_state = torch.load(
            pretrained_path,
            map_location="cpu",
        )
        self.resmodel.load_state_dict(
            pretrained_state
        )

        self.resmodel.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.resmodel(x)


class TransposedConvDecoder(nn.Module):
    """
    与原始 Full FCM 中的转置卷积解码器完全一致。
    """

    def __init__(
        self,
        input_channels: int,
    ):
        super().__init__()

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(
                input_channels,
                16,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                16,
                32,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32,
                32,
                kernel_size=3,
                stride=1,
                padding=2,
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32,
                1,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.deconv(x)


class ComplexModel(nn.Module):
    """
    删除专用加性CO₂响应支路后的对照模型。

    输入
    ----
    x:
        [B, 3, 8, 90, 180]

        默认变量顺序与Full FCM一致：
        x[:, 0] = temperature
        x[:, 1] = CO₂
        x[:, 2] = AOD

    输出
    ----
    prediction:
        [B, 90, 180]
    """

    def __init__(
        self,
        resnet_pretrained_path: str = "../resnet18-5c106cde.pth",
    ):
        super().__init__()

        # 三个变量的ResNet输入流保持不变。
        self.conv_nets = nn.ModuleList([
            Resnet18(
                pretrained_path=(
                    resnet_pretrained_path
                )
            )
            for _ in range(3)
        ])

        # LSTM结构保持不变。
        self.lstm = nn.LSTM(
            input_size=1000 * 3,
            hidden_size=2048,
            num_layers=4,
            batch_first=True,
        )

        # 解码器保持不变。
        self.conv_decoder = (
            TransposedConvDecoder(
                input_channels=1
            )
        )

        # CO₂投影路径保持不变。
        self.co2_proj = nn.Sequential(
            nn.Linear(
                90 * 180,
                512,
            ),
            nn.ReLU(),
            nn.Linear(
                512,
                256,
            ),
        )

        # 最终空间映射保持不变。
        self.fc = nn.Linear(
            142 * 254,
            90 * 180,
        )

        # 注意：这里不再定义 self.co2_response。

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        与Full FCM保持相同的数据流，仅删除最终加性CO₂响应项。
        """
        if x.ndim != 5:
            raise ValueError(
                "输入x必须为5维张量"
                "[B, V, T, H, W]，"
                f"当前形状为{tuple(x.shape)}。"
            )

        (
            batch_size,
            variable_count,
            time_count,
            height,
            width,
        ) = x.shape

        if variable_count != 3:
            raise ValueError(
                "模型要求3个输入变量，"
                f"当前V={variable_count}。"
            )

        if time_count != 8:
            raise ValueError(
                "模型按8个月输入窗口设计，"
                f"当前T={time_count}。"
            )

        if (height, width) != (90, 180):
            raise ValueError(
                "模型要求空间尺寸为90×180，"
                f"当前为{height}×{width}。"
            )

        cnn_outputs = []

        # 与Full FCM相同：逐时间、逐变量提取ResNet特征。
        for time_index in range(
            time_count
        ):
            variable_features = []

            for variable_index in range(
                variable_count
            ):
                input_variable = x[
                    :,
                    variable_index,
                    time_index,
                    :,
                    :,
                ].unsqueeze(1)

                output_variable = (
                    self.conv_nets[
                        variable_index
                    ](
                        input_variable
                    )
                )

                variable_features.append(
                    output_variable
                )

            cnn_outputs.append(
                torch.cat(
                    variable_features,
                    dim=1,
                )
            )

        # [B, T, 3000]
        cnn_sequence = torch.stack(
            cnn_outputs,
            dim=1,
        )

        # [B, T, 2048]
        lstm_output, _ = self.lstm(
            cnn_sequence
        )

        # [B, 2048]
        lstm_last = lstm_output[
            :,
            -1,
            :,
        ]

        # 保留Full FCM中的CO₂投影特征。
        co2_last = x[
            :,
            1,
            -1,
            :,
            :,
        ].reshape(
            batch_size,
            -1,
        )

        # [B, 256]
        co2_feature = self.co2_proj(
            co2_last
        )

        # [B, 2304]
        combined = torch.cat(
            [
                lstm_last,
                co2_feature,
            ],
            dim=1,
        )

        # 2304 = 36 × 64
        combined = combined.reshape(
            batch_size,
            1,
            36,
            64,
        )

        # [B, 1, 142, 254]
        decoded = self.conv_decoder(
            combined
        )

        decoded = decoded.reshape(
            batch_size,
            -1,
        )

        # [B, 90, 180]
        output = self.fc(
            decoded
        ).reshape(
            batch_size,
            90,
            180,
        )

        # 与Full FCM的唯一区别：
        # 不再计算或添加专用CO₂响应项。
        return output


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    """
    返回可训练参数总数，便于记录消融模型规模。
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def compare_shared_parameter_shapes(
    no_additive_model: nn.Module,
    full_state_dict: dict,
) -> Tuple[
    list[str],
    list[str],
]:
    """
    可选检查工具：
    检查本模型与Full FCM checkpoint中共享参数的形状是否一致。

    返回
    ----
    compatible_keys:
        名称和形状均一致的参数。
    incompatible_keys:
        同名但形状不同的参数。

    注意
    ----
    该函数仅用于结构核对，不建议用Full FCM权重替代公平从头训练。
    """
    current_state = (
        no_additive_model.state_dict()
    )

    compatible_keys = []
    incompatible_keys = []

    for key, value in current_state.items():
        if key not in full_state_dict:
            continue

        if (
            tuple(value.shape)
            == tuple(
                full_state_dict[key].shape
            )
        ):
            compatible_keys.append(key)
        else:
            incompatible_keys.append(key)

    return (
        compatible_keys,
        incompatible_keys,
    )


if __name__ == "__main__":
    """
    结构与输出尺寸测试。

    该测试只验证前向传播，不执行训练。
    """
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = ComplexModel().to(device)
    model.eval()

    example_input = torch.randn(
        1,
        3,
        8,
        90,
        180,
        device=device,
    )

    with torch.no_grad():
        example_output = model(
            example_input
        )

    print(
        "Input shape:",
        tuple(
            example_input.shape
        ),
    )
    print(
        "Output shape:",
        tuple(
            example_output.shape
        ),
    )
    print(
        "Trainable parameters:",
        count_trainable_parameters(
            model
        ),
    )

    assert (
        tuple(example_output.shape)
        == (1, 90, 180)
    )

    print(
        "No-additive-CO2 model "
        "forward test passed."
    )
