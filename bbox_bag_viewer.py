#!/usr/bin/env python3
import argparse
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Int32MultiArray


FRAME_W = 1280
FRAME_H = 720
FOV_H_DEG = 90.0
FOV_V_DEG = 60.0


@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def normalize_bbox(a, b, c, d, w, h) -> Optional[BBox]:
    x1, y1, x2, y2 = a, b, c, d

    # Detect (x, y, w, h)
    if x2 < x1 or y2 < y1:
        x1, y1, x2, y2 = a, b, a + c, b + d

    x1 = clamp(x1, 0, w - 1)
    y1 = clamp(y1, 0, h - 1)
    x2 = clamp(x2, 0, w - 1)
    y2 = clamp(y2, 0, h - 1)

    if x2 <= x1 or y2 <= y1:
        return None

    return BBox(x1, y1, x2, y2)


class BBoxViewer(Node):
    def __init__(self, topic: str):
        super().__init__("bbox_bag_viewer")

        qos = QoSProfile(depth=10)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        qos.durability = DurabilityPolicy.VOLATILE

        self.latest_bbox: Optional[BBox] = None
        self.latest_time = time.time()

        self.create_subscription(Int32MultiArray, topic, self.cb, qos)
        self.get_logger().info(f"Subscribed to {topic}")

    def cb(self, msg: Int32MultiArray):
        if len(msg.data) < 4:
            return
        bb = normalize_bbox(*msg.data[:4], FRAME_W, FRAME_H)
        if bb:
            self.latest_bbox = bb
            self.latest_time = time.time()


def run_spin(node, stop_event):
    while rclpy.ok() and not stop_event.is_set():
        rclpy.spin_once(node, timeout_sec=0.05)


def start_bag_play(bag_path, rate=None):
    cmd = ["ros2", "bag", "play", bag_path]
    if rate:
        cmd += ["--rate", str(rate)]
    return subprocess.Popen(cmd, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))


def find_terminal():
    for term in ["gnome-terminal", "konsole", "xterm"]:
        if subprocess.call(["which", term], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
            return term
    return None


def start_topic_echo(topic):
    term = find_terminal()
    cmd = [term, "-e", f"ros2 topic echo {topic}"]

    return subprocess.Popen(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", default="2026-01-12_10-32-30/")
    parser.add_argument("--topic", default="/tracker/selected_bbox")
    parser.add_argument("--no-play", action="store_true")
    parser.add_argument("--rate", type=float)
    args = parser.parse_args()

    rclpy.init()
    node = BBoxViewer(args.topic)

    stop_event = threading.Event()
    spin_thread = threading.Thread(target=run_spin, args=(node, stop_event), daemon=True)
    spin_thread.start()

    bag_proc = None
    if not args.no_play:
        bag_proc = start_bag_play(args.bag, args.rate)

    echo_proc = start_topic_echo(args.topic)

    cv2.namedWindow("selected_bbox", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("selected_bbox", FRAME_W, FRAME_H)

    try:
        while True:
            frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

            bb = node.latest_bbox
            age = time.time() - node.latest_time

            if bb and age < 1.0:
                cv2.rectangle(frame, (bb.x1, bb.y1), (bb.x2, bb.y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{bb.x1},{bb.y1},{bb.x2},{bb.y2}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "waiting for /tracker/selected_bbox (q to quit)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("selected_bbox", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

            if bag_proc and bag_proc.poll() is not None:
                break

    finally:
        stop_event.set()
        spin_thread.join(timeout=1.0)

        if bag_proc and bag_proc.poll() is None:
            bag_proc.terminate()

        if echo_proc and echo_proc.poll() is None:
            echo_proc.terminate()

        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
