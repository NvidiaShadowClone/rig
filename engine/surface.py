"""Full-resolution measurements with fixed-size temporary arrays."""
import numpy as np

def measures(vertices,indices):
    """Lengths for pairs, twice the triangle area for triples."""
    values=np.empty(len(indices),float)
    for start in range(0,len(indices),16384):
        part=indices[start:start+16384]
        a=np.take(vertices,part[:,0],axis=0)
        d=np.take(vertices,part[:,1],axis=0)
        d-=a
        if part.shape[1]==3:
            c=np.take(vertices,part[:,2],axis=0)
            c-=a
            d=np.cross(d,c)
        values[start:start+len(part)]=np.sqrt(np.einsum("ij,ij->i",d,d))
    return values
