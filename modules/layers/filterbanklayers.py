import torch
import torch.nn as nn
from .ndnlayer import NDNLayer
import numpy as np
from torch.nn import functional as F
from torch.nn import Parameter
from .specialtylayers import Tlayer
from copy import deepcopy

#class FilterbankLayer(NDNLayer):
class FilterbankLayer(Tlayer):
    """
    A layer that applies an affine transformation to each filter in the filter bank.
    """

    def __init__(
        self, input_dims=None, num_filters=None, 
        fb_path=None,
        M=96,  
        shared_transform=True,
        pos_init=None, transform_init=None,
        # standard layer stuff
        NLtype:str='lin',
        pos_constraint=0,
        num_inh:int=0,
        bias:bool=False,
        output_norm=None,
        reg_vals:dict=None,
        num_lags=None, # strip it out if its there
        **kwargs):
        """
        Initialize the FilterbankLayer

        Args:
            fb_path: path and filename of the filterbank to load
            M: number of components to load from the filterbank (default 96)
            shared_transform: whether to share affine transformation parameters across all filters (default True)
            input_dims: dimensions of the input
            num_filters: number of filters in the layer
            pos_init: initial position of the filters
            transform_init: initial transformation of the filters
            ...
        """

        num_chan = input_dims[0]

        # Tlayer dims are set by input_dims and num_lags
        super().__init__(
            input_dims=[num_chan, M, 1,1], 
            num_lags=1, 
            num_filters=num_filters, reg_vals=reg_vals,
            output_norm=output_norm, num_inh=num_inh, pos_constraint=pos_constraint,
            NLtype=NLtype, bias=bias, 
            **kwargs)

        self.input_dims = deepcopy(input_dims)
        self.filter_dims = deepcopy(input_dims) # lags will get overwritten but otherwise should match
        self.folded_dims = np.prod(self.filter_dims[:3])

        # This is for NDNLayer but neets to be Tlayer initialization
        #filter_dims = (M, 1, 1, 1)  
        #super().__init__(
        #    input_dims=input_dims,num_filters=num_filters, reg_vals=reg_vals, filter_dims=filter_dims,
        #    output_norm=output_norm, num_inh=num_inh, pos_constraint=pos_constraint,
        #    NLtype=NLtype, bias=bias, **kwargs)

        self.M = int(M)
        if input_dims[2] == 1:
            self.num_space_dims = 1
        else: #2d space
            self.num_space_dims = 2

        # Load filterbank
        #assert fb_path is not None, "fb_path must be provided (full path included)"
        # loads filterbank into self.filterbank, and sets self.fb_dims, M
        if fb_path is not None:
            self.load_filterbank(path=fb_path)
        else:
            print( "FilterbankLayer: Remember to load a filterbank with load_filters(path)")
            self.fb_dims = None
            self.filterbank = None
 
        #if pos_init is None:
        #    c0 = self.input_dims[1] // 2, self.input_dims[2] // 2  # center of the input field
        #else:
        #    c0 = deepcopy(pos_init)

        if shared_transform:
            self.transform = Parameter(torch.zeros((4, 1), dtype=torch.float32)) # 4xN transformation matrix for all filters in the filterbank: dx, dy, log-scaling, theta
            # initial locations
            self.register_buffer('locs', torch.ones((self.num_space_dims, 1), dtype=torch.float32)) # x,y (or possibly y,x) locations for each all filter
        else:
            self.transform = Parameter(torch.zeros((4, num_filters), dtype=torch.float32)) # 4xN transformation matrix for all filters in the filterbank: dx, dy, log-scaling, theta
            #self.locs = Parameter(torch.ones((self.num_space_dims, num_filters), dtype=torch.float32)) # x,y (or possibly y,x) locations for each output filter
            self.register_buffer('locs', torch.ones((self.num_space_dims, 1), dtype=torch.float32)) # x,y (or possibly y,x) locations for each all filter

        if transform_init is not None:
            self.transform.data = torch.as_tensor(transform_init, dtype=torch.float32)

        #self.set_parameters(val=False, name='locs')
        if pos_init is None:
            self.locs *= self.input_dims[1] / 2
        else:
            self.locs.data = torch.as_tensor(pos_init, dtype=torch.float32)

        #self.A = torch.nn.Parameter(torch.as_tensor(A, dtype=torch.float32).clone())
        #self.transforms = Parameter(torch.zeros((4, num_filters, self.sdim))) 
        #self.set_parameters(val=False, name='transform')
        # 4xN transformation matrix for each filter in the filterbank: dx, dy, log-scaling, theta

        #self.sw_pos = sw_pos
        #self.num_lags = num_lags
        #self.Wd, self.nlag, self.size, self.lag_last = Wd, nlag, size, lag_last
        #for name, x in (('filterbank', filterbank), ('c0', c0), ('s0', s0), ('origin', origin)):
        #    self.register_buffer(name, None if x is None else torch.as_tensor(x, dtype=torch.float32))
    # END FilterbankLayer.__init__()

    def preprocess_weights(self):
        """
        self.transforms (formally A) = affine transform paramters: 4 for each filter:
            dx, dy: shift in pixels from the starting center. The actual center is c0 + (dx, dy).
            ls: log of the size change. The actual scale is s0 · exp(ls). A larger ls makes the 
                filter smaller in the stimulus. Over the allowed range of ±0.5, the footprint goes 
                from ×1.65 (at −0.5) to ×0.61 (at +0.5).
            θ: rotation in radians, counter-clockwise in the (axis 0, axis 1) plane. θ = 0 is the 
                horizontal reference.
            # optional fifth: la = log of the aspect ratio. The actual aspect ratio is exp(la). 
                A larger la makes the filter taller in the stimulus. Over the allowed range of ±0.5, 
                the footprint goes from ×1.65 (at +0.5) to ×0.61 (at −0.5).
        
        Now adding that the input channel dimension can be > 1 (NCH), in which case filterbank is applied
        to each channel separately, and the outputs are summed across channels. The output of this layer 
        is a linear combination of the filterbank outputs, with weights given by self.weight.

        filterbank (Wd*Wd*nlag, M), weight (M, n), A (4 or 5, n), c0 (2, n), s0 (n,) ->(n, size, size, nlag), or (n, nlag, size, size) if lag_last=False.
        size, origin: the output grid. Default (origin None) is the full size x size field, pixel (i, j) at field coordinates (i, j). For a stimulus crop pass
        a (2, n) integer-valued origin = field coordinates (axis 0, axis 1) of the crop's first pixel (crop_origin), then stim[:, :, i0:i0 + size, j0:j0 + size] lines up.
        """

        NCH = self.input_dims[0]
        Wd = self.fb_dims[0]  # this should be set by imported filter bank
        nlags = self.fb_dims[2]
        half = self.fb_dims[0] // 2
        c0 = self.locs

        # filterbank and weights
        w = self.weight.reshape(NCH, self.M, self.num_filters)  # (NCH, M, n)
        #r = (self.filterbank @ self.weight).T.reshape(self.num_filters, Wd, Wd, nlags).permute(0, 3, 1, 2)       # canonical patterns, (n, lag, qx, qy)
        r = (self.filterbank @ w).reshape(NCH, Wd, Wd, nlags, self.num_filters).permute(4, 0, 3, 1, 2)  # (NF, NCH, lag, qx, qy)
        r = r.reshape(-1, self.num_filters*NCH*nlags, Wd, Wd)  # (NF, extra_dims, L, L)

        # Affine transform details
        dx, dy, ls, th = self.transform[0], self.transform[1], self.transform[2], self.transform[3]
        s = (torch.exp(self.precise_scaling(ls)))[:, None, None]  # assume starting scale of 1
        #dx, dy, ls, th = self.transform[0], self.transform[1], 0.5*torch.tanh(self.transform[2]), self.transform[3]
        #s = torch.exp(ls)[:, None, None]      
        #la = self.transform[4] if self.transform.shape[0] == 5 else torch.zeros_like(dx)

        # build grid for sampling from filterbank to 60x60 (full res)
        ar = torch.arange(self.input_dims[1], dtype=torch.float32, device=self.weight.device)
        I, J = torch.meshgrid(ar, ar, indexing='ij')
        I, J = I[None], J[None]
        di = I - (c0[0] + dx)[:, None, None]   # pixel minus the filter's center
        dj = J - (c0[1] + dy)[:, None, None]
        c, sn = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
        qx = s * (c * di + sn * dj)  # canonical coordinates of every field pixel
        qy = s * (-sn * di + c * dj)
        #qx = s * torch.exp(la / 2)[:, None, None] * (c * di + sn * dj)  # canonical coordinates of every field pixel
        #qy = s * torch.exp(-la / 2)[:, None, None] * (-sn * di + c * dj)
        grid = torch.stack([2 * (qy + half) / (Wd - 1) - 1, 2 * (qx + half) / (Wd - 1) - 1], -1)  # grid_sample wants (x = width = qy, y = height = qx) in [-1, 1]

        out = F.grid_sample(r, grid, mode='bicubic', padding_mode='zeros', align_corners=True) * s[:, None]
        out = out.reshape([self.num_filters, NCH, nlags, self.input_dims[1], self.input_dims[2]]).permute(1, 3, 4, 2, 0).contiguous()
        return out.reshape([-1, self.num_filters]) 
        #if self.num_filters > 1:
        #    out = (F.grid_sample(
        #        r.reshape(-1, nlags*self.num_filters, Wd, Wd),
        #        grid, mode='bicubic', padding_mode='zeros', align_corners=True) * s[:, None]).reshape(
        #            self.num_filters, nlags, self.input_dims[1], self.input_dims[2])
        #else:
        #    out = F.grid_sample(r, grid, mode='bicubic', padding_mode='zeros', align_corners=True) * s[:, None]     # grid_sample is channels first: the lags are the channels
        #return out.permute(2, 3, 1, 0).contiguous().reshape([-1, self.num_filters]) 
    # END FilterbankLayer.preprocess_weights()

    def precise_scaling(self, u):
        """
        fancy scaling that maps the range of u to a log scale s that is always 
        inside [S_LO, S_HI], with u = 0 giving S_MED. The mapping is a sigmoid 
        in log space, with a bias B that makes the median footprint (S_MED) correspond
        to u = 0."""
        import math
        fbL = self.fb_dims[0]  # filter width in pixels
        S_LO, S_HI = fbL / 60, fbL / 12      # footprint limits: 60 px (the whole field) and 12 px
        S_MED = fbL / 25                    # start at the median kQs footprint (25 px); kLs: 17 / 30
        LO, HI = math.log(S_LO), math.log(S_HI)
        B = math.log((math.log(S_MED) - LO) / (HI - math.log(S_MED)))
        return LO + (HI - LO) * torch.sigmoid(u + B)
    # END FilterbankLayer.precise_scaling()

    @property
    def angle(self):
        return 180-self.transform[3].cpu().detach().numpy()*180/np.pi

    @property
    def scale(self):
        return self.fb_dims[0] / torch.exp(self.precise_scaling(self.transform[2])).cpu().detach().numpy()

    def load_filterbank(self, path):
        """
        Read a bank file (stageB/bank/*.npz). 
        Could returns filterbank (Wd*Wd*nlag, M) float32 tensor (default M = all 96 stored components), Wd, nlag."""
        z = np.load(path, allow_pickle=False)
        comps = z['components']  # (Mmax, Wd, Wd, nlag), ordered by variance carried
        M_read = comps.shape[0] 
        if M_read < self.M:
            print(f"Warning: requested M={self.M} components, but only {M_read} available in {path}. Using {M_read}.")
            self.M = M_read

        #self.filterbank = torch.as_tensor(np.ascontiguousarray(comps[:M].reshape(M, -1).T), dtype=torch.float32)
        self.register_buffer('filterbank', torch.as_tensor(
            np.ascontiguousarray(comps[:self.M].reshape(self.M, -1).T), dtype=torch.float32))
        # Modify relevant layer parameters based on filterbank dimensions
        self.fb_dims = (comps.shape[1], comps.shape[2], comps.shape[3])
        self.num_lags = self.fb_dims[2]
        self.filter_dims[3] = self.num_lags
        #return torch.as_tensor(np.ascontiguousarray(comps[:M].reshape(self.M, -1).T)), comps.shape[1], comps.shape[3]
    # END FilterbankLayer.load_filterbank()

    #@staticmethod
    #def crop_origin(c0, size):
    #    """c0 (2, n) -> origin (2, n): integer field coordinates (axis 0, axis 1) of the first pixel of a size x size crop centered on round(c0)
    #    (fixed during fitting: it uses c0, not c0 + shift)."""
    #    return torch.round(c0) - size // 2

    #@staticmethod
    #def crop_size(s0, Wd=17, max_ls=0.5, max_shift=4.0, margin=2):
    #    """Smallest crop (pixels) that holds the rendered filter for every allowed transform: the window of half-width Wd//2 (+ margin for the bicubic stencil)
    #    seen at the smallest allowed scale s0 exp(-max_ls) (the filter is largest there), plus the largest shift. Returns an int array, one per filter."""
    #    return (2 * np.ceil((Wd // 2 + margin) / (np.asarray(s0, float) * np.exp(-max_ls)) + max_shift)).astype(int)

    #@staticmethod
    #def load_table(Q, M, ids=None):
     #   """Rows ids (default all) of a projection table Q = np.load('tables/proj_kQs_*.npz' or 'proj_kLs_*.npz') for the version with M components, as float32 tensors:
     #   weight (M, n), A (4, n) (5 for an aspect table), c0 (2, n), s0 (n,). Pass these with the same M-component filterbank (load_filterbank(path, M))."""
     #   ids = np.arange(len(Q['s0'])) if ids is None else np.asarray(ids)
     #   f = lambda x: torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))
     #   return f(Q['a_%d' % M][ids].T), f(Q['p_%d' % M][ids].T), f(Q['c0'][ids].T), f(Q['s0'][ids])
    # END FilterbankLayer.load_table()

    def _layer_abbrev(self):
        return 'filtbank'

    @classmethod
    def layer_dict(cls, fb_path=None, M=96, num_filters=1, **kwargs):
        """"""
        #assert bias is False, "SoftplusLayer: bias must not be set -- it is determined"
        Ldict = super().layer_dict(num_filters=num_filters,**kwargs)

        # Added arguments
        Ldict['layer_type'] = 'filterbank'
        Ldict['fb_path'] = fb_path
        Ldict['M'] = int(M)
        #del Ldict['shared_transform'] #= shared_transform
        del Ldict['num_lags'], Ldict['initialize_center'], Ldict['res_layer']
        return Ldict
    # END FilterbankLayer.layer_dict()

    #def forward(self, x):
    #    """Forward pass of the FilterbankLayer"""
    #    ws = render_filters(self.B, self.a, self.p, self.c0, self.s0, self.Wd, self.nlag, self.size, self.origin, self.lag_last)
    #    return y
    # END FilterbankLayer.forward()


class GQMBankLayer(FilterbankLayer):
    """
    A specialized layer that uses the Filterbank layer with 3 filters specifically and a single
    shared transform, with first filter linear and the two following quadratic.
    """

    def __init__(
        self, input_dims=None, num_filters=None, 
        fb_path=None,
        M=96,  
        shared_transform=True,
        pos_init=None, transform_init=None,
        # standard layer stuff
        reg_vals:dict=None,
        num_lags=None, # strip it out if its there
        **kwargs):
        """
        Initialize the GQMBankLayer

        Args:
            fb_path: path and filename of the filterbank to load
            M: number of components to load from the filterbank (default 96)
            input_dims: dimensions of the input
            pos_init: initial position of the filters
            transform_init: initial transformation of the filters
            ...
        """
        super().__init__(
            input_dims=input_dims, num_filters=3, M = M, shared_transform=True, fb_path=fb_path,
            reg_vals=reg_vals, NLtype='lin', bias=False,
            pos_init=pos_init, transform_init=transform_init, 
            **kwargs)
        
        self.output_dims[0] = 1
        self.num_outputs = 1
        # END GQMBankLayer.__init__()


    def _layer_abbrev(self):
        return 'gqmlayer'

    @classmethod
    def layer_dict(cls, fb_path=None, M=96, **kwargs):
        """"""
        #assert bias is False, "SoftplusLayer: bias must not be set -- it is determined"
        Ldict = super().layer_dict(fb_path=fb_path, shared_transform=True, **kwargs)
        # Added arguments
        Ldict['layer_type'] = 'gqmfilterbank'
        Ldict['fb_path'] = fb_path
        Ldict['M'] = int(M)
        #del Ldict['shared_transform']
        del Ldict['num_filters'], Ldict['bias'], Ldict['NLtype']  
        return Ldict
    # END GQMBankLayer.layer_dict()

    def forward(self, x):
        """Forward pass of the GQMBankLayer """
        # Processes through the three filters linearly
        y = super().forward(x)
        #z = (y[:,0] + y[:,1]**2 + y[:,2]**2)
        #return z.unsqueeze(1)  # linear + quadratic terms
        return (y[:,0] + y[:,1]**2 + y[:,2]**2).unsqueeze(1)  # linear + quadratic terms
    # END GQMBankLayer.forward()
