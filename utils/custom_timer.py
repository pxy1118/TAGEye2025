"""
自定义计时器工具类
用于测量代码执行时间
"""

import time


class CustomTimer:
    """计时器类，用于测量代码块执行时间"""

    def __init__(self, name=None):
        """
        初始化计时器

        Args:
            name: 可选的计时器名称，用于输出日志
        """
        self.name = name
        self.start_time = None

    def __enter__(self):
        """
        上下文管理器入口，开始计时
        """
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口，结束计时并打印结果
        """
        elapsed_time = time.time() - self.start_time
        if self.name:
            print(f"[{self.name}] 耗时: {elapsed_time:.4f} 秒")
        else:
            print(f"耗时: {elapsed_time:.4f} 秒")
