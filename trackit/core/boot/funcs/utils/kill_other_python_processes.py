import os


# This function kills all other processes that run the same Python executable as the current process, except the
# current process and its parent process.
# Used for auto hyper-parameter tuning.
def kill_other_python_processes():
    self_pid = os.getpid()
    parent_pid = os.getppid()
    import psutil
    executable = psutil.Process(self_pid).exe()
    for proc in psutil.process_iter():
        try:
            if proc.exe() == executable:
                pid = proc.pid
                if pid == self_pid or pid == parent_pid:
                    continue
                else:
                    proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
