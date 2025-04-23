"""
裁判系统通信模块
用于与裁判系统进行通信，发送队伍信息和识别结果
"""

import socket
import struct


class RefereeBoxCommunicator:
    """裁判系统通信类"""

    def __init__(self, ip="192.168.1.66", port=6666):
        """
        初始化裁判系统通信类

        Args:
            ip: 裁判盒的IP地址，默认为192.168.1.66
            port: 裁判盒的端口号，默认为6666
        """
        self.socket = None
        self.referee_box_ip = ip
        self.referee_box_port = port

    def connect(self, timeout=5):
        """
        连接到裁判盒

        Args:
            timeout: 连接超时时间，单位为秒

        Returns:
            连接成功返回True，否则返回False和错误信息
        """
        # 设置超时时间
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.settimeout(timeout)

        try:
            # 尝试连接
            self.socket.connect((self.referee_box_ip, self.referee_box_port))
            print("成功连接至裁判盒！")
            return True  # 连接成功，返回True
        except socket.timeout:
            # 处理超时异常
            print("连接超时")
            return False, "连接超时"  # 返回False和错误信息
        except Exception as e:
            # 处理其他异常
            print(f"连接至裁判盒出错: {e}")
            return False, str(e)  # 返回False和错误信息
        finally:
            # 清除超时设置
            self.socket.settimeout(None)

    def send_data(self, data_type, data):
        """
        发送数据到裁判盒

        Args:
            data_type: 数据类型
                0: 队伍信息
                1: 识别结果
                2: 结果文件内容
                3: 其他命令(如转台)
            data: 要发送的数据
        """
        if not self.socket:
            print("Error: 还未连接至裁判盒！")
            return False

        try:
            # 构造数据包
            data_length = len(data)
            packet = struct.pack("!ii", data_type, data_length) + data.encode("utf-8")

            # 发送数据
            self.socket.sendall(packet)
            print("成功发送数据！")
            return True
        except Exception as e:
            print(f"发送数据出错: {e}")
            return False

    def send_file_content(self, file_path):
        """
        发送文件内容到裁判盒

        Args:
            file_path: 要发送的文件路径

        Returns:
            发送成功返回True，否则返回False
        """
        if not self.socket:
            print("Error: 还未连接至裁判盒！")
            return False

        try:
            with open(file_path, "rb") as file:
                file_content = file.read()

            # 构造数据包
            data_type = 2  # 文件类型为2
            data_length = len(file_content)
            packet = struct.pack("!ii", data_type, data_length) + file_content

            # 发送数据
            self.socket.sendall(packet)
            print("成功发送文件内容！")
            return True
        except Exception as e:
            print(f"发送文件内容出错: {e}")
            return False

    def disconnect(self):
        """
        断开与裁判盒的连接
        """
        if self.socket:
            try:
                self.socket.close()
                self.socket = None
                print("与裁判盒断开连接")
                return True
            except Exception as e:
                print(f"断开连接出错: {e}")
                return False
