from tangent31 import *
t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
for job in itertools.product([29,30],pairs29.kinds,[32,64],range(12700,12708)):
 run(job)
