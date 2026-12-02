"""Build the small driver against the exact Unitiger solver object from the supplied CMake build."""
from pathlib import Path
import os
import shlex
import subprocess
import sys

build=Path(sys.argv[1]).resolve(strict=True)
dest=Path(__file__).parent.resolve()
cmake=build/'CMakeFiles/unitiger.dir'
flags=[]
for line in (cmake/'flags.make').read_text().splitlines():
    if line.startswith(('CXX_FLAGS =','CXX_DEFINES =','CXX_INCLUDES =')):
        flags.extend(shlex.split(line.split('=',1)[1]))
subprocess.run(['c++',*flags,'-I'+str(build),'-c',str(dest/'block8.cpp'),'-o',str(dest/'block8.o')],check=True)
link=shlex.split((cmake/'link.txt').read_text())
link=[t for t in link if not (t.endswith('.cpp.o') and not t.endswith('mms_solver.cpp.o'))]
link.insert(link.index('-o'),str(dest/'block8.o'))
link[link.index('-o')+1]=str(dest/'block8')
# The tiny driver does not initialize HPX; call its real main directly.
link=[t for t in link if t!='-Wl,-wrap=main' and not t.endswith('/libhpx_wrap.a')]
subprocess.run(link,check=True,cwd=build)

