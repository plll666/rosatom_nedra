import numpy as np
from .lateral_sampling import distant_layer_patches, supported_band


def scene():
    image = np.full((240,1800,3),255,np.uint8)
    image[80:83] = 30; image[150:153] = 30
    # The local area is blank; repeat symbols only farther from the shaft.
    image[100:135:8, 1100:1600:10] = 0
    chains = [dict(id=name,path_px=[[0,y],[1799,y]]) for name,y in [('upper',81),('lower',151)]]
    well = dict(axis=[[700,50],[700,200]])
    layer = dict(top_point_px=[700,81],bottom_point_px=[700,151])
    return image, chains, well, layer


def test_find_distant_symbols_and_exclude_neighbouring_shaft():
    image,chains,well,layer=scene()
    neighbour=dict(axis=[[1200,50],[1200,200]])
    image[50:201,1198:1203]=0
    patches,diag=distant_layer_patches(image,well,layer,[],chains,[well,neighbour],[0,0,1800,240])
    assert patches and diag['reason']=='measured_band'
    assert all(p['bbox'][0]>1000 for p in patches)
    for p in patches:
        xa,ya,xb,yb=p['bbox']
        if xa<=1200<xb:
            assert not p['valid_mask'][:,1200-xa].any()


def test_missing_boundary_does_not_extrapolate_a_layer():
    image,chains,well,layer=scene()
    patches,diag=distant_layer_patches(image,well,layer,[],chains[:1],[well],[0,0,1800,240])
    assert not patches and diag['reason']=='missing_measured_boundary'


def test_stop_at_a_long_missing_stroke_before_distant_texture():
    image,chains,well,layer=scene()
    image[80:83,850:1000]=255
    band,diag=supported_band(image,layer['top_point_px'],layer['bottom_point_px'],[],chains,[well],[0,0,1800,240])
    assert band['xs'][-1]<900
    patches,_=distant_layer_patches(image,well,layer,[],chains,[well],[0,0,1800,240])
    assert patches==[]


def test_cannot_cross_pinching_boundaries():
    image,chains,well,layer=scene()
    chains[1]['path_px']=[[0,151],[700,151],[1000,81],[1799,50]]
    band,_=supported_band(image,layer['top_point_px'],layer['bottom_point_px'],[],chains,[well],[0,0,1800,240])
    assert band['xs'][-1]<1000


def test_stop_when_third_boundary_enters_the_band():
    image,chains,well,layer=scene()
    image[115:118,900:1800]=30
    chains.append(dict(id='split',path_px=[[900,116],[1799,116]]))
    patches,diag=distant_layer_patches(image,well,layer,[],chains,[well],[0,0,1800,240])
    assert patches==[]
    assert diag['x_range_px'][1]<1000
