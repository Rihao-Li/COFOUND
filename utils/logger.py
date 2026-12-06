import os
import re
from datetime import datetime
from . import utils
"""
logger class is used to write log to file
"""
class Logger:
    def _open(self):
        self.file = open(self.path, 'a+')
    def __init__(self, logname= None,  logdir= '../results/logs/', time_format = '%Y-%m-%d %H:%M:%S'):
        """
        :param logname:
        :param logdir: all results are collected in results
        :param time_format:
        """
        self.logdir = logdir
        self.time_format = time_format
        utils.create_path(self.logdir)
        if not logname:
            logname = datetime.now().strftime(self.time_format)+".log"
        self.path = create_logname(logdir, logname)
        self._open()
        self.levels = {"info": " [info] ", "highlight": " [highlight] ", "warning": " [warning] ", "error": " [error] "}
        self.highlight(f"The log is saved in {os.path.abspath(self.path)}")
    def close(self):
        self.file.close()


    def info(self, log, to_file = True, timer = True):
        self._write(log, to_file,  timer, "info")


    def highlight(self, log, to_file = True, timer = True):
        self._write(log, to_file,  timer, "highlight")


    def warning(self, log, to_file = True, timer = True):
        self._write(log, to_file,  timer, "warning")


    def error(self, log, to_file = True, timer = True):
        self._write(log, to_file,  timer, "error")

    def _write(self, log, to_file, timer, level):
        if timer:
            timers = datetime.now().strftime(self.time_format)
            log = timers + self.levels[level] + log
        self._print_color(log + "\n", level)
        if to_file:
            self.file.write(log + "\n")

    def _print_color(self, log, level):
        if level == "info":
            print(log)
        if level == "highlight":
            print(f"\033[4;31;255m{log}\033[0m")
        if level == "warning":
            print(f"\033[0;33;255m{log}\033[0m")
        if level == "error":
            print(f"\033[0;31;255m{log}\033[0m")


def create_logname(logdir, logname):
    file = os.path.join(logdir, logname)
    if os.path.exists(file):
        pattern = re.compile(".log")
        name = pattern.split(logname)[0]
        count = 1
        file = os.path.join(logdir, f"{name}({count}).log")
        while(os.path.exists(file)):
            count += 1
            file = os.path.join(logdir, f"{name}({count}).log")
    os.mknod(file)
    return file
