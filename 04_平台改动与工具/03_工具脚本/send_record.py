"""向仿真桥接发送一条 record 指令（用于端到端验证抖动补丁）。

用法：
  python send_record.py begin
  python send_record.py success
  python send_record.py fail
"""
import json
import socket
import sys

PORT = 5560
cmd = sys.argv[1] if len(sys.argv) > 1 else "begin"

s = socket.create_connection(("127.0.0.1", PORT), timeout=5.0)
s.settimeout(5.0)
s.sendall((json.dumps({"record": cmd}) + "\n").encode())
# 读一行确认（桥接会回 ack 或遥测）
try:
    data = s.recv(4096)
    print(f"[send] 已发送 record={cmd}，回包 {len(data)} 字节：{data[:120]!r}")
except socket.timeout:
    print(f"[send] 已发送 record={cmd}（无回包）")
s.close()
