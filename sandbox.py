"""
Sandbox for safe code execution and evaluation.
Adapted from the Mercury benchmark (https://github.com/Elfsong/Mercury).
"""

import contextlib
import io
import os
import signal
import tempfile
import time
from multiprocessing import Manager, Process
from typing import Dict


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    def read(self, *args, **kwargs):
        raise IOError("Write-only stream")

    def readline(self, *args, **kwargs):
        raise IOError("Write-only stream")

    def readlines(self, *args, **kwargs):
        raise IOError("Write-only stream")

    def readable(self, *args, **kwargs):
        return False


class RedirectStdin(contextlib._RedirectStream):
    _stream = "stdin"


class Sandbox:
    @staticmethod
    @contextlib.contextmanager
    def time_limit(seconds):
        def signal_handler(signum, frame):
            raise TimeoutException("Timed out")

        signal.setitimer(signal.ITIMER_REAL, seconds)
        signal.signal(signal.SIGALRM, signal_handler)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    @staticmethod
    @contextlib.contextmanager
    def swallow_io():
        stream = WriteOnlyStringIO()
        with contextlib.redirect_stdout(stream):
            with contextlib.redirect_stderr(stream):
                with RedirectStdin(stream):
                    yield

    @staticmethod
    @contextlib.contextmanager
    def create_tempdir():
        with tempfile.TemporaryDirectory() as dirname:
            with Sandbox.chdir(dirname):
                yield dirname

    @staticmethod
    @contextlib.contextmanager
    def chdir(root):
        if root == ".":
            yield
            return
        cwd = os.getcwd()
        os.chdir(root)
        try:
            yield
        except BaseException as exc:
            raise exc
        finally:
            os.chdir(cwd)

    @staticmethod
    def reliability_guard(maximum_memory_bytes=None):
        """Disable destructive functions to prevent generated code from causing harm."""
        import builtins

        builtins.exit = None
        builtins.quit = None

        import faulthandler
        faulthandler.disable()

        import platform
        if platform.system() != "Darwin":
            if maximum_memory_bytes is not None:
                import resource
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    (maximum_memory_bytes, maximum_memory_bytes),
                )
                resource.setrlimit(
                    resource.RLIMIT_DATA,
                    (maximum_memory_bytes, maximum_memory_bytes),
                )
                if not platform.uname().system == "Darwin":
                    resource.setrlimit(
                        resource.RLIMIT_STACK,
                        (maximum_memory_bytes, maximum_memory_bytes),
                    )

        os.kill = None
        os.system = None
        os.putenv = None
        os.remove = None
        os.removedirs = None
        os.rmdir = None
        os.fchdir = None
        os.setuid = None
        os.fork = None
        os.forkpty = None
        os.killpg = None
        os.rename = None
        os.renames = None
        os.truncate = None
        os.replace = None
        os.unlink = None
        os.fchmod = None
        os.fchown = None
        os.chmod = None
        os.chown = None
        os.chroot = None
        os.lchflags = None if hasattr(os, "lchflags") else None
        os.lchmod = None if hasattr(os, "lchmod") else None
        os.lchown = None
        os.getcwd = None
        os.chdir = None

        import shutil
        shutil.rmtree = None
        shutil.move = None
        shutil.chown = None

        import subprocess
        subprocess.Popen = None

        __builtins__["help"] = None

        import sys
        sys.modules["ipdb"] = None
        sys.modules["joblib"] = None
        sys.modules["resource"] = None
        sys.modules["psutil"] = None
        sys.modules["tkinter"] = None

    @staticmethod
    def unsafe_execute(sample, result):
        with Sandbox.create_tempdir():
            Sandbox.reliability_guard()
            try:
                namespace = {}
                exec("import re", namespace)
                exec("import itertools", namespace)
                exec("import collections", namespace)
                exec("import heapq", namespace)
                exec("import math", namespace)
                exec("import bisect", namespace)
                exec("import functools", namespace)
                exec("import string", namespace)
                exec("import operator", namespace)
                exec("import typing", namespace)
                exec("from typing import *", namespace)
                exec("from collections import *", namespace)
                exec("from itertools import *", namespace)
                exec("from heapq import *", namespace)
                exec("from bisect import *", namespace)
                exec("from functools import *", namespace)
                exec("from math import *", namespace)
                exec("def print(*args, **kwargs): pass", namespace)

                # Define common data structures used in LeetCode problems
                exec("""
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
""", namespace)

                total, passed_count = 0, 0
                runtime = 0

                with Sandbox.swallow_io():
                    with Sandbox.time_limit(sample["timeout"]):
                        try:
                            exec(sample["solution"], namespace)
                            exec("solution = Solution()", namespace)
                            exec(sample["convert_offline"], namespace)
                            exec(sample["evaluate_offline"], namespace)
                        except Exception:
                            result.append({"status": "failed@load", "runtime": 0})
                            return

                        try:
                            start_time = time.time()
                            for test_case in sample["test_cases"]:
                                namespace["inputs"] = test_case["input"]
                                namespace["expected"] = test_case["expected"]
                                exec(
                                    "inputs, expected = convert_offline(inputs, expected)",
                                    namespace,
                                )
                                exec(
                                    f"outputs = solution.{sample['entry_point']}(*inputs)",
                                    namespace,
                                )
                                exec(
                                    "passed = evaluate_offline(inputs, outputs, expected)",
                                    namespace,
                                )
                                total += 1
                                passed_count += 1 if namespace["passed"] else 0
                            end_time = time.time()
                            runtime = end_time - start_time
                        except Exception:
                            result.append({"status": "failed@eval", "runtime": 0})
                            return

                if total > 0 and total == passed_count:
                    result.append({"status": "passed", "runtime": runtime})
                else:
                    result.append(
                        {"status": f"failed@cases({passed_count}/{total})", "runtime": 0}
                    )

            except TimeoutException:
                result.append({"status": "timeout", "runtime": 0})
            except Exception:
                result.append({"status": "failed@unknown", "runtime": 0})

    @staticmethod
    def run_sample(sample) -> Dict:
        with Manager() as manager:
            result = manager.list()
            p = Process(target=Sandbox.unsafe_execute, args=(sample, result))
            p.start()
            p.join(timeout=sample["timeout"] + 1)
            if p.is_alive():
                p.kill()

            if not result:
                result.append({"status": "timeout", "runtime": 0})

            return {
                "status": result[0]["status"],
                "runtime": result[0].get("runtime", 0),
            }
