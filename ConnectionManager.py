
class ConnectionManager():
    def __init__(self):
        self.ip2pid = {}
        self.pid2ip = {}
    
    def setConnection(self, ip, pid):
        if ip not in self.ip2pid:
            self.ip2pid[ip] = []
        
        self.ip2pid[ip].append(pid)
        self.pid2ip[pid] = ip

    # get latest Pid (previous pids are disconnected one)
    def getPid(self, ip):
        return self.ip2pid[ip][-1] if ip in self.ip2pid else False

    def getIp(self, pid):
        return self.pid2ip[pid] if pid in self.pid2ip else False