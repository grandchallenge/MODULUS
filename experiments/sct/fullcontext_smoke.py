"""Full-context, all-site integration smoke. Not a competitive benchmark."""
import sys
import fullstack as fs

# Repeated complete site sweeps, two directions at one position. A smaller budget
# intentionally tests full-length mechanics rather than learning efficiency.
fs.PROBES=2
fs.POSITIONS=1
fs.EXPLOIT=0
fs.POOL=0
sys.argv=[sys.argv[0],"--method","sct","--seed","0","--cycles","4","--seq","2048","--output","../wp05-fullcontext"]
fs.main()
