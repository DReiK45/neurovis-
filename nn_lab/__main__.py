"""CLI: python -m nn_lab train|demo"""
import argparse


def main():
    parser = argparse.ArgumentParser(prog="nn_lab", description="Нейросеть с нуля на numpy")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="обучить сеть на цифрах")
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.add_argument("--batch", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=0.003)
    p_train.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p_train.add_argument("--hidden", type=int, default=32)
    p_train.add_argument("--save", default=None, help="сохранить веса в файл .npz")

    p_demo = sub.add_parser("demo", help="быстрое обучение и показ предсказаний ASCII-артом")
    p_demo.add_argument("--epochs", type=int, default=30)

    args = parser.parse_args()

    import numpy as np
    from .nn import MLP
    from .data import load_digits_data, split_data

    X, y = load_digits_data()
    X_tr, y_tr, X_te, y_te = split_data(X, y)

    if args.cmd == "train":
        net = MLP(sizes=(64, args.hidden, 10), seed=0, optimizer=args.optimizer, lr=args.lr)
        net.train(X_tr, y_tr, epochs=args.epochs, batch=args.batch,
                  x_val=X_te, y_val=y_te, verbose=True)
        if args.save:
            net.save(args.save)
            print(f"веса сохранены: {args.save}")
        return

    # demo: короткое обучение, потом ASCII-предсказания
    net = MLP(sizes=(64, 24, 10), seed=0)
    net.train(X_tr, y_tr, epochs=args.epochs, batch=32, verbose=False)
    acc = net.accuracy(X_te, y_te)
    print(f"точность на тесте после {args.epochs} эпох: {acc:.2%}\n")
    rng = np.random.default_rng(7)
    shown = 0
    for i in rng.permutation(len(X_te)):
        if shown >= 5:
            break
        digit = X_te[i].reshape(8, 8) * 16.0
        pred = int(net.predict(X_te[i:i + 1])[0])
        true = int(y_te[i])
        print(f"образец: сеть говорит {pred}, на самом деле {true}"
              f" {'✓' if pred == true else '✗'}")
        for row in digit:
            print("".join("#" if v > 8 else ("+" if v > 3 else ".") for v in row))
        print()
        shown += 1


if __name__ == "__main__":
    main()
