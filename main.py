#!/usr/bin/env python
import argparse
import os
import torch

torch.manual_seed(0)

from flearn.servers.serveravg import FedAvg
from flearn.servers.serverfedl import FEDL
from flearn.servers.serverefed import EFed  # 新增EFed
from flearn.trainmodel.models import *
from flearn.trainmodel.gtsrb_models import MclrGTSRB, CNNTraffic
from utils.plot_utils import *


def main(dataset, algorithm, model, batch_size, learning_rate, hyper_learning_rate, L, num_glob_iters,
         local_epochs, optimizer, clients_per_round, rho, times,
         # EFed特定参数
         psi, mu_init, mu_max, rho_mu, epsilon_init, nu, kappa_l):
    for i in range(times):
        print("---------------Running time:------------", i)

        # === 生成模型（GTSRB or 其它数据集）===
        if str(dataset).lower() == "gtsrb":
            from utils.model_utils import GTSRB_CONF
            cls_whitelist = GTSRB_CONF.get('class_whitelist', None)
            n_classes = len(cls_whitelist) if cls_whitelist else 43

            mname = str(model).lower()
            if mname in ["gtsrb_mclr", "mclr"]:
                model = (MclrGTSRB(num_classes=n_classes, in_chw=(3, 32, 32)), "gtsrb_mclr")
            elif mname in ["gtsrb_cnn", "cnn", "dnn"]:
                model = (CNNTraffic(num_classes=n_classes), "gtsrb_cnn")
            else:
                print("[INFO] Unknown model for GTSRB; defaulting to gtsrb_cnn.")
                model = (CNNTraffic(num_classes=n_classes), "gtsrb_cnn")

        else:
            if model == "mclr":     model = (Mclr_Logistic(), model)
            if model == "linear":   model = (Linear_Regression(40, 1), model)
            if model == "dnn":      model = (DNN(), model)

        # 轻量前向检查
        net = model[0] if isinstance(model, tuple) else model
        was_training = net.training
        net.eval()
        with torch.no_grad():
            dummy = torch.randn(4, 3, 32, 32) if str(dataset).lower() == "gtsrb" else torch.randn(4, 784)
            out = net(dummy)
        print("DEBUG: model output shape =", tuple(out.shape))

        if was_training:
            net.train()
        else:
            net.train()

        # === 选择联邦算法 ===
        if algorithm == "FedAvg":
            server = FedAvg(dataset, algorithm, model, batch_size, learning_rate, hyper_learning_rate, L,
                            num_glob_iters, local_epochs, optimizer, clients_per_round, rho, i)
        elif algorithm == "FEDL":
            server = FEDL(dataset, algorithm, model, batch_size, learning_rate, hyper_learning_rate, L,
                          num_glob_iters, local_epochs, optimizer, clients_per_round, rho, i)
        elif algorithm == "EFed":
            # 使用EFed算法
            server = EFed(dataset, algorithm, model, batch_size, learning_rate, hyper_learning_rate, L,
                          num_glob_iters, local_epochs, optimizer, clients_per_round, rho, i,
                          psi=psi, mu_init=mu_init, mu_max=mu_max, rho_mu=rho_mu,
                          epsilon_init=epsilon_init, nu=nu, kappa_l=kappa_l)

        server.train()
        server.test()

    # 汇总图表
    if str(dataset).lower() in ["mnist", "femnist", "linear_synthetic", "logistic_synthetic"]:
        average_data(num_users=clients_per_round, loc_ep1=local_epochs, Numb_Glob_Iters=num_glob_iters, lamb=L,
                     learning_rate=learning_rate, hyper_learning_rate=hyper_learning_rate, algorithms=algorithm,
                     batch_size=batch_size, dataset=dataset, rho=rho, times=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # === 基础参数 ===
    parser.add_argument("--dataset", type=str, default="GTSRB",
                        choices=["Mnist", "Femnist", "Linear_synthetic", "Logistic_synthetic", "GTSRB"])
    parser.add_argument("--model", type=str, default="gtsrb_cnn",
                        choices=["linear", "mclr", "dnn", "gtsrb_mclr", "gtsrb_cnn"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.05, help="Local learning rate")
    parser.add_argument("--hyper_learning_rate", type=float, default=0.2, help="Learning rate of FEDL")
    parser.add_argument("--L", type=int, default=0, help="Regularization term")
    parser.add_argument("--num_global_iters", type=int, default=500)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--algorithm", type=str, default="EFed",
                        choices=["FEDL", "FedAvg", "EFed"])  # 添加EFed选项
    parser.add_argument("--clients_per_round", type=int, default=12, help="Number of Users per round")
    parser.add_argument("--rho", type=float, default=0, help="Conditon Number")
    parser.add_argument("--times", type=int, default=1, help="running time")

    # === EFed特定参数 ===
    parser.add_argument("--psi", type=int, default=5,
                        help="Communication period (every psi rounds)")
    parser.add_argument("--mu_init", type=float, default=0.01,
                        help="Initial penalty parameter μ")
    parser.add_argument("--mu_max", type=float, default=10.0,
                        help="Maximum penalty parameter μ")
    parser.add_argument("--rho_mu", type=float, default=1.5,
                        help="Growth factor for μ")
    parser.add_argument("--epsilon_init", type=float, default=1e-3,
                        help="Initial convergence criterion ε")
    parser.add_argument("--nu", type=float, default=0.9,
                        help="Decay factor for convergence criterion ε")
    parser.add_argument("--kappa_l", type=int, default=5,
                        help="Local training rounds threshold")

    # === GTSRB划分控制 ===
    parser.add_argument("--num_users", type=int, default=20, help="GTSRB总客户端数")
    parser.add_argument("--iid", action="store_true", help="GTSRB是否使用IID划分")
    parser.add_argument("--alpha", type=float, default=10, help="GTSRB Dirichlet浓度")
    parser.add_argument("--seed", type=int, default=42, help="GTSRB随机种子")
    parser.add_argument("--gtsrb_classes", type=str, default="0,1,2,3,4",
                        help="仅保留的类别ID（0-42），逗号分隔")
    parser.add_argument("--train_fraction", type=float, default=0.0,
                        help="训练集按比例随机抽样")
    parser.add_argument("--train_limit", type=int, default=0,
                        help="训练集全局最多保留多少样本")
    parser.add_argument("--test_limit", type=int, default=0,
                        help="测试集最多保留多少样本")
    parser.add_argument("--every_k", type=int, default=0,
                        help="训练集按步长抽样")
    parser.add_argument("--max_per_client", type=int, default=0,
                        help="每个客户端最多保留多少训练样本")

    args = parser.parse_args()

    print("=" * 80)
    print("Summary of training process:")
    print("Algorithm: {}".format(args.algorithm))
    print("Batch size: {}".format(args.batch_size))
    print("Learning rate       : {}".format(args.learning_rate))
    print("Hyper learning rate : {}".format(args.hyper_learning_rate))
    print("Subset of users    : {}".format(args.clients_per_round))
    print("Local rounds       : {}".format(args.local_epochs))
    print("Global rounds      : {}".format(args.num_global_iters))
    print("Dataset            : {}".format(args.dataset))
    print("Local Model        : {}".format(args.model))

    if args.algorithm == "EFed":
        print("\nEFed Specific Parameters:")
        print(f"Communication period (ψ): {args.psi}")
        print(f"Initial penalty (μ_init): {args.mu_init}")
        print(f"Max penalty (μ_max): {args.mu_max}")
        print(f"Local rounds threshold (κ_l): {args.kappa_l}")
        print(f"Initial convergence criterion (ε_init): {args.epsilon_init}")
        print(f"Convergence decay factor (ν): {args.nu}")

    if str(args.dataset).lower() == "gtsrb":
        print(f"GTSRB partition cfg -> users={args.num_users}, iid={args.iid}, alpha={args.alpha}, seed={args.seed}")
    print("=" * 80)

    # 配置GTSRB
    if str(args.dataset).lower() == "gtsrb":
        import utils.model_utils as mu

        cls_whitelist = [int(s) for s in args.gtsrb_classes.split(",") if
                         s.strip().isdigit()] if args.gtsrb_classes else None
        if cls_whitelist and len(cls_whitelist) == 0:
            cls_whitelist = None

        mu.GTSRB_CONF = {
            'num_users': args.num_users,
            'iid': args.iid,
            'alpha': args.alpha,
            'seed': args.seed,
            'root': '/home/a123456/fede_code/FEDL_pytorch-master-traffic/data/GTSRB',
            'img_size': 32,
            'class_whitelist': cls_whitelist,
        }

    main(
        dataset=args.dataset,
        algorithm=args.algorithm,
        model=args.model,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hyper_learning_rate=args.hyper_learning_rate,
        L=args.L,
        num_glob_iters=args.num_global_iters,
        local_epochs=args.local_epochs,
        optimizer=args.optimizer,
        clients_per_round=args.clients_per_round,
        rho=args.rho,
        times=args.times,
        # EFed参数
        psi=args.psi,
        mu_init=args.mu_init,
        mu_max=args.mu_max,
        rho_mu=args.rho_mu,
        epsilon_init=args.epsilon_init,
        nu=args.nu,
        kappa_l=args.kappa_l
    )