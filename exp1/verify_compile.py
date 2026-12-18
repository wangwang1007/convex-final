import run
from sparse_compile import sparse_compile
for n in [3,10,25,50,100]:
    ref=run.models_for(n,.001)['Cvxpylayers']
    with sparse_compile(True):test=run.models_for(n,.001)['Cvxpylayers']
    for field in ('c','A'):
        a,b=[getattr(x.compiler,field) for x in (ref,test)]
        assert a.shape==b.shape and (a-b).nnz==0
    assert ref.cone_dims==test.cone_dims
    print('PASS',n,'A, c and cone dimensions identical')
