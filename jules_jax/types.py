"""JAX PyTree data structures for JULES-JAX configuration, parameters, state, forcing, and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import jax
import jax.numpy as jnp

Array = jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[],
    meta_fields=[
        "n_pft",
        "n_nvg",
        "n_soil_layers",
        "n_snow_layers",
        "l_vg_soil",
        "soilhc_method",
        "l_spec_albedo",
        "i_snow_cond_parm",
        "i_grain_growth_opt",
        "l_et_metamorph",
        "l_soil_sat_down",
        "can_model",
        "stomata_model",
        "mo_n_its",
        "stom_n_its",
        "soil_htc_n_its",
        "timestep",
    ],
)
@dataclass(frozen=True)
class JulesConfig:
    """Static (compile-time) model configuration switches and dimensions.

    All fields are static metadata in JAX PyTrees so that ``jax.jit`` specializes
    control flow cleanly without tracing conflicts.
    """

    n_pft: int = 5  # Broadleaf, Needleleaf, C3 grass, C4 grass, Shrub
    n_nvg: int = 4  # Urban, Lake, Bare soil, Land ice
    n_soil_layers: int = 4  # Standard JULES 4 soil layers
    n_snow_layers: int = 3  # Multi-layer snowpack layers (0 for bulk zero-layer)

    # Soil physics options
    l_vg_soil: bool = False  # False: Brooks-Corey/Clapp-Hornberger; True: van Genuchten
    soilhc_method: int = 2  # 1: Cox99, 2: Simplified Johansen75, 3: Chadburn15
    l_soil_sat_down: bool = True  # Push supersaturated soil moisture downward

    # Radiation & surface options
    l_spec_albedo: bool = True  # Use spectral snow/canopy albedo vs diagnostic all-band
    can_model: int = 3  # 1: no canopy hc, 2: radiative canopy, 3: radiative + thermal hc
    stomata_model: str = "jacobs"  # "jacobs" or "medlyn"

    # Snow physics options
    i_snow_cond_parm: int = 0  # 0: Yen (1981), 1: Calonne et al. (2011)
    i_grain_growth_opt: int = 0  # 0: Marshall (1989), 1: Taillandier et al. (2007)
    l_et_metamorph: bool = False  # Equitemperature snow metamorphism in compaction

    # Fixed iteration counts for JIT/grad compatibility
    mo_n_its: int = 5  # Monin-Obukhov iterations (fcdch)
    stom_n_its: int = 3  # Canopy climate iterations (sf_stom)
    soil_htc_n_its: int = 3  # Freeze-thaw iterations (soil_htc)

    # Timestep length in seconds (default 1800 s = 30 min)
    timestep: float = 1800.0

    @property
    def n_tiles(self) -> int:
        return self.n_pft + self.n_nvg


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PFTParams:
    """Plant Functional Type (PFT) parameters of shape ``(n_pft,)``.

    Defaults follow JULES vn8.3 GL4 5-PFT configuration:
    ``[Broadleaf tree, Needleleaf tree, C3 grass, C4 grass, Shrub]``.
    """

    c3: Array  # 1.0 for C3, 0.0 for C4
    alpha: Array  # Quantum efficiency (mol CO2 / mol PAR photons)
    f0: Array  # CI/CA at zero humidity deficit (Jacobs)
    dqcrit: Array  # Critical specific humidity deficit (kg/kg)
    g1_stomata: Array  # Medlyn stomatal slope parameter (kPa^0.5)
    glmin: Array  # Minimum leaf conductance for H2O (m/s)
    neff: Array  # Scale factor relating Vcmax to leaf N (mol CO2 m-2 s-1 kgC kgN-1)
    nl0: Array  # Top leaf nitrogen concentration (kgN / kgC)
    fd: Array  # Scale factor for dark respiration
    q10_leaf: Array  # Q10 factor for leaf respiration / Vcmax
    tlow: Array  # Lower temperature threshold for photosynthesis (deg C)
    tupp: Array  # Upper temperature threshold for photosynthesis (deg C)
    kpar: Array  # PAR extinction coefficient (-)
    kext: Array  # Light extinction coefficient for canopy cover (-)
    omega: Array  # Leaf scattering coefficient for PAR (-)
    alpar: Array  # Leaf reflectance in PAR (-)
    alnir: Array  # Leaf reflectance in NIR (-)
    albsnf_max: Array  # Snow-free full-canopy albedo (-)
    albsnc_max: Array  # Snow-covered full-canopy albedo (-)
    albsnc_min: Array  # Snow-covered bare/low-LAI albedo (-)
    emis: Array  # Longwave emissivity (-)
    rootd: Array  # Exponential rooting depth (m)
    canht: Array  # Canopy height (m)
    lai: Array  # Leaf area index (m2/m2)
    dz0v_dh: Array  # Ratio of momentum roughness length z0m to canopy height (-)
    z0hm: Array  # Ratio of z0h to z0m (-)
    catch0: Array  # Minimum canopy water capacity (kg/m2)
    dcatch_dlai: Array  # Rate of change of canopy capacity with LAI (kg/m2)
    infil_f: Array  # Infiltration enhancement factor (-)
    a_wl: Array  # Allometric coefficient relating target woody biomass to LAI
    b_wl: Array  # Allometric exponent relating target woody biomass to LAI
    a_ws: Array  # Ratio of total to respiring stem wood
    eta_sl: Array  # Live stemwood coefficient (kg C / m / LAI)
    sigl: Array  # Specific density of leaf carbon (kg C / m2 leaf)
    r_grow: Array  # Growth respiration fraction (-)
    nr_nl: Array  # Ratio of root N to leaf N
    ns_nl: Array  # Ratio of stem N to leaf N


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NvegParams:
    """Non-vegetated surface tile parameters of shape ``(n_nvg,)``.

    Defaults follow JULES vn8.3 GL4 4-non-veg tiles:
    ``[Urban, Inland water/Lake, Bare soil, Land ice]``.
    """

    albsnf: Array  # Snow-free albedo (-1 uses soil albedo for bare soil)
    albsnc: Array  # Snow-covered albedo
    emis: Array  # Longwave emissivity
    z0m: Array  # Momentum roughness length (m)
    z0hm: Array  # Ratio of z0h to z0m
    catch: Array  # Surface water capacity (kg/m2)
    ch: Array  # Surface areal heat capacity (J K-1 m-2)
    vf: Array  # Fractional cover for surface heat coupling
    gs: Array  # Surface conductance (m/s)
    infil_f: Array  # Infiltration enhancement factor


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SoilParams:
    """Soil hydraulic and thermal parameters of shape ``(n_soil_layers,)``."""

    dz: Array  # Soil layer thicknesses (m)
    b: Array  # Brooks-Corey / Clapp-Hornberger exponent (or VG 1/(n-1))
    sathh: Array  # Saturated soil matric suction head (m) (or 1/alpha for VG)
    satcon: Array  # Saturated hydraulic conductivity (kg m-2 s-1)
    sm_sat: Array  # Volumetric soil moisture at saturation (m3/m3)
    sm_crit: Array  # Volumetric soil moisture at critical point (m3/m3)
    sm_wilt: Array  # Volumetric soil moisture at wilting point (m3/m3)
    hcap: Array  # Dry soil volumetric heat capacity (J m-3 K-1)
    hcon: Array  # Dry soil thermal conductivity (W m-1 K-1)
    albsoil: Array  # Scalar snow-free bare soil albedo (-)
    emis_soil: Array  # Scalar bare soil emissivity (-)
    confrac: Array  # Convective precipitation fractional area (-)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SnowParams:
    """Snowpack physical parameters (scalars / 1D arrays)."""

    dzsnow: Array  # Prescribed maximum snow layer thicknesses (m), shape (n_snow_layers,)
    r0: Array  # Fresh snow grain radius (microns)
    rmax: Array  # Maximum snow grain radius (microns)
    amax_vis: Array  # Maximum fresh snow albedo in VIS (-)
    amax_nir: Array  # Maximum fresh snow albedo in NIR (-)
    rho_snow_const: Array  # Bulk snow density for zero-layer scheme (kg/m3)
    rho_snow_fresh: Array  # Fresh snowfall density (kg/m3)
    snow_hcon: Array  # Bulk snow thermal conductivity (W m-1 K-1)
    maskd: Array  # Snow masking depth parameter (m-1)
    a_snow_et: Array  # ET metamorphism parameter a (s-1)
    b_snow_et: Array  # ET metamorphism parameter b (K-1)
    c_snow_et: Array  # ET metamorphism parameter c (m3 kg-1)
    rho_snow_et_crit: Array  # ET metamorphism critical density (kg m-3)
    soot: Array  # Snow soot mass mixing ratio (kg/kg)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SurfaceParams:
    """General land-surface coupling & photosynthesis scalar parameters."""

    beta1: Array  # Collatz co-limitation factor 1
    beta2: Array  # Collatz co-limitation factor 2
    fwe_c3: Array  # Collatz export-limitation factor for C3
    fwe_c4: Array  # Collatz export-limitation factor for C4
    hleaf: Array  # Specific heat capacity of leaves (J K-1 kgC-1)
    hwood: Array  # Specific heat capacity of wood (J K-1 kgC-1)
    z1_uv: Array  # Reference height for wind forcing (m)
    z1_tq: Array  # Reference height for temperature/humidity forcing (m)
    zh: Array  # Atmospheric boundary-layer depth (m)
    co2_mmr: Array  # Atmospheric CO2 mass mixing ratio (kg CO2 / kg air)
    tile_frac: Array  # Surface tile fractions, shape (n_tiles,), sums to 1


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class JulesParams:
    """Complete differentiable parameter PyTree for JULES-JAX."""

    pft: PFTParams
    nveg: NvegParams
    soil: SoilParams
    snow: SnowParams
    surface: SurfaceParams


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class JulesState:
    """Prognostic state PyTree carried across timesteps in ``jax.lax.scan``."""

    # Surface tile prognostics, shape (n_tiles,)
    tstar_surft: Array  # Tile skin temperature (K)
    canopy_surft: Array  # Canopy intercepted liquid water (kg/m2)
    snow_surft: Array  # Tile lying snow mass on ground (kg/m2)
    snowdepth_surft: Array  # Tile snow depth (m)
    rgrain_surft: Array  # Surface snow grain radius (microns)
    rho_snow_grnd_surft: Array  # Bulk snowpack density (kg/m3)

    # Multi-layer snowpack prognostics, shape (n_tiles, n_snow_layers)
    sice_surft: Array  # Snow layer ice mass (kg/m2)
    sliq_surft: Array  # Snow layer liquid water mass (kg/m2)
    tsnow_surft: Array  # Snow layer temperature (K)
    ds_surft: Array  # Snow layer thickness (m)
    rho_snow_surft: Array  # Snow layer density (kg/m3)
    rgrainl_surft: Array  # Snow layer grain radius (microns)

    # Soil column prognostics, shape (n_soil_layers,)
    t_soil: Array  # Soil layer temperature (K)
    smcl: Array  # Total soil moisture content per layer (kg/m2)
    sthu: Array  # Unfrozen soil moisture as fraction of saturation (-)
    sthf: Array  # Frozen soil moisture as fraction of saturation (-)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Forcing:
    """Single-timestep meteorological forcing PyTree (scalars for 1 point; vmap over batch)."""

    sw_down: Array  # Downward shortwave radiation (W/m2)
    lw_down: Array  # Downward longwave radiation (W/m2)
    t_air: Array  # Air temperature at z1_tq (K)
    q_air: Array  # Specific humidity at z1_tq (kg/kg)
    pstar: Array  # Surface air pressure (Pa)
    u_wind: Array  # Zonal wind speed at z1_uv (m/s)
    v_wind: Array  # Meridional wind speed at z1_uv (m/s)
    rain: Array  # Liquid precipitation rate (kg m-2 s-1)
    snowfall: Array  # Solid precipitation rate (kg m-2 s-1)
    cosz: Array  # Cosine of solar zenith angle (-)
    diff_frac: Array = field(default_factory=lambda: jnp.asarray(0.2))  # Diffuse SW fraction (-)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Diagnostics:
    """Per-timestep diagnostic outputs returned alongside the next ``JulesState``."""

    # Gridbox radiation & surface energy fluxes (W/m2)
    albedo_gb: Array  # Gridbox broadband surface albedo (-)
    sw_net_gb: Array  # Gridbox net shortwave radiation (W/m2)
    lw_net_gb: Array  # Gridbox net longwave radiation (W/m2)
    radnet_gb: Array  # Gridbox net radiation (W/m2)
    ftl_gb: Array  # Gridbox sensible heat flux H (W/m2)
    le_gb: Array  # Gridbox latent heat flux LE (W/m2)
    fqw_gb: Array  # Gridbox total moisture flux E (kg m-2 s-1)
    surf_ht_flux_gb: Array  # Gridbox ground heat flux G (W/m2)
    tstar_gb: Array  # Gridbox radiative/mean skin temperature (K)

    # Carbon & vegetation diagnostics (kg C m-2 s-1)
    gpp_gb: Array  # Gridbox gross primary productivity (kg C m-2 s-1)
    npp_gb: Array  # Gridbox net primary productivity (kg C m-2 s-1)
    resp_p_gb: Array  # Gridbox plant respiration (kg C m-2 s-1)
    gc_surft: Array  # Tile canopy/surface conductance (m/s), shape (n_tiles,)
    fsmc_pft: Array  # Soil moisture stress factor per PFT (-), shape (n_pft,)

    # Hydrology & snow diagnostics (kg m-2 s-1)
    ecan_gb: Array  # Canopy evaporation rate (kg m-2 s-1)
    esoil_gb: Array  # Soil evaporation + transpiration rate (kg m-2 s-1)
    ei_gb: Array  # Snow sublimation rate (kg m-2 s-1)
    melt_gb: Array  # Total snowmelt rate (kg m-2 s-1)
    throughfall_gb: Array  # Canopy throughfall rate (kg m-2 s-1)
    surf_roff_gb: Array  # Surface runoff rate (kg m-2 s-1)
    sub_surf_roff_gb: Array  # Subsurface drainage runoff rate (kg m-2 s-1)
    taux: Array  # Zonal surface wind stress (N/m2)
    tauy: Array  # Meridional surface wind stress (N/m2)
