"""
线性回归实验 - 房价预测
从网络下载房价数据并绘制损失曲线和梯度曲线
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import requests
import zipfile


# ==================== 设置字体 ====================
def set_font():
    """设置Matplotlib字体，支持中文和负号显示"""
    try:
        font_paths = fm.findSystemFonts(fontpaths=None, fontext='ttf')

        chinese_fonts = ['SimHei', 'Microsoft YaHei', 'Microsoft JhengHei',
                         'SimSun', 'STSong', 'STKaiti']

        font_path = None
        for font_name in chinese_fonts:
            for path in font_paths:
                if font_name in path or font_name.lower() in path.lower():
                    font_path = path
                    break
            if font_path:
                break

        if font_path:
            font_prop = fm.FontProperties(fname=font_path)
            plt.rcParams['font.sans-serif'] = [font_prop.get_name(), 'DejaVu Sans', 'Arial Unicode MS']
        else:
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False

    except Exception as e:
        print(f"设置字体失败: {e}")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False


# 初始化字体设置
set_font()


# ==================== 1. 下载并读取房价数据 ====================
def download_house_data():
    url = "https://github.com/ageron/handson-ml/raw/master/datasets/housing/housing.tgz"

    print("正在下载房价数据...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open('housing.tgz', 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print("数据下载完成")

        with zipfile.ZipFile('housing.tgz', 'r') as zip_ref:
            zip_ref.extractall('.')
            print("文件解压完成")

        return load_housing_data()

    except Exception as e:
        print(f"下载失败: {e}")
        print("使用模拟数据进行演示...")
        return generate_simulated_data()


def load_housing_data():
    data = []
    with open('housing.csv', 'r') as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 10:
                try:
                    median_income = float(parts[7])
                    median_house_value = float(parts[10])
                    data.append([median_income, median_house_value])
                except:
                    continue

    data = np.array(data)
    X = data[:, 0].reshape(-1, 1)
    Y = data[:, 1].reshape(-1, 1)

    X = (X - np.mean(X)) / np.std(X)
    Y = (Y - np.mean(Y)) / np.std(Y)

    print(f"数据加载完成: {len(X)} 条数据")
    return X, Y


def generate_simulated_data():
    np.random.seed(42)
    n_samples = 20640
    X = np.random.randn(n_samples, 1) * 1.5 + 3.8
    true_w = 0.6
    true_b = 0.0
    noise = np.random.randn(n_samples, 1) * 0.4
    Y = true_w * X + true_b + noise

    print(f"使用模拟数据: {n_samples} 条数据")
    return X, Y


# ==================== 2. 定义损失函数 ====================
def compute_loss(X, Y, w, b):
    n = len(X)
    y_pred = w * X + b
    loss = np.mean((y_pred - Y) ** 2) / 2
    return loss


# ==================== 3. 计算梯度 ====================
def compute_gradients(X, Y, w, b):
    n = len(X)
    y_pred = w * X + b

    dw = np.mean((y_pred - Y) * X)
    db = np.mean(y_pred - Y)

    return dw, db


# ==================== 4. 梯度下降 ====================
def gradient_descent(X, Y, learning_rate=0.1, iterations=100):
    w = 0.0
    b = 0.0

    loss_history = []
    dw_history = []
    db_history = []

    for i in range(iterations):
        dw, db = compute_gradients(X, Y, w, b)

        w = w - learning_rate * dw
        b = b - learning_rate * db

        loss = compute_loss(X, Y, w, b)
        loss_history.append(loss)
        dw_history.append(dw)
        db_history.append(db)

        if (i + 1) % 10 == 0:
            print(f"迭代 {i + 1}/{iterations}: loss={loss:.6f}, w={w:.4f}, b={b:.4f}")

    return w, b, loss_history, dw_history, db_history


# ==================== 5. 绘制曲线 ====================
def plot_all_results(loss_history, dw_history, db_history, X, Y, w, b):

    # 创建第一个图像：损失曲线和梯度曲线（3个子图）
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(range(len(loss_history)), loss_history, color='#1f77b4', linewidth=2)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curve')
    axes[0].grid(True, linestyle='--', alpha=0.7)

    axes[1].plot(range(len(dw_history)), dw_history, color='#ff7f0e', linewidth=2)
    axes[1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('dL/dw')
    axes[1].set_title('Gradient of w')
    axes[1].grid(True, linestyle='--', alpha=0.7)

    axes[2].plot(range(len(db_history)), db_history, color='#2ca02c', linewidth=2)
    axes[2].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('dL/db')
    axes[2].set_title('Gradient of b')
    axes[2].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig('1_gradient_descent_curves.png', dpi=150, bbox_inches='tight')
    print("✓ 图像1/2 已保存: 1_gradient_descent_curves.png")
    plt.show()
    plt.close()  # 关闭当前图像，避免影响下一个

    # 创建第二个图像：拟合结果
    plt.figure(figsize=(10, 6))
    plt.scatter(X, Y, color='#1f77b4', alpha=0.3, label='House Price Data')
    plt.plot(X, w * X + b, color='#ff7f0e', linewidth=3,
             label=f'Fitted Line: Y = {w:.3f}*X + {b:.3f}')
    plt.xlabel('Median Income (Normalized)')
    plt.ylabel('Median House Value (Normalized)')
    plt.title('Linear Regression Fitting')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('2_house_price_fitting.png', dpi=150, bbox_inches='tight')
    print("✓ 图像2/2 已保存: 2_house_price_fitting.png")
    plt.show()
    plt.close()  # 关闭当前图像


# ==================== 主函数 ====================
def main():
    print("=" * 70)
    print("Linear Regression Experiment - House Price Prediction")
    print("=" * 70)

    X, Y = download_house_data()

    print("\nStarting gradient descent training...")
    w, b, loss_history, dw_history, db_history = gradient_descent(X, Y)

    print(f"\nTraining completed!")
    print(f"Final parameters: w = {w:.4f}, b = {b:.4f}")

    print("\nGenerating images...")
    plot_all_results(loss_history, dw_history, db_history, X, Y, w, b)

    print("\nExperiment completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()