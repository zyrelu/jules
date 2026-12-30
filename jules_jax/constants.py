"""Physical constants ported directly from JULES vn8.3 Fortran parameter modules.

Source mapping:
- ``src/params/standalone/planet_constants_mod_jls.F90``
- ``src/params/standalone/water_constants_mod_jls.F90``
- ``src/science/params/csigma_mod.F90``
- ``src/science/params/ccarbon_mod.F90``
- ``src/science/params/c_rmol_mod.F90``
- ``src/science/params/c_surf_mod.F90``
- ``src/control/shared/jules_surface_mod.F90``
- ``src/control/shared/jules_soil_mod.F90``
- ``src/control/shared/jules_snow_mod.F90``
"""

import math

# ---------------------------------------------------------------------------
# Planetary & atmospheric constants (planet_constants_mod_jls.F90)
# ---------------------------------------------------------------------------
VKMAN: float = 0.4  # Von Karman's constant (-)
R_DRY: float = 287.05  # Gas constant for dry air (J kg-1 K-1)
CP: float = 1005.0  # Specific heat of dry air at constant pressure (J kg-1 K-1)
PREF: float = 100000.0  # Reference surface pressure (Pa)
REPSILON: float = 0.62198  # Ratio of molecular weights of water and dry air (-)
PLANET_RADIUS: float = 6371229.0  # Earth mean radius (m)
G: float = 9.80665  # Mean gravitational acceleration (m s-2)

KAPPA: float = R_DRY / CP  # r / cp
C_VIRTUAL: float = 1.0 / REPSILON - 1.0  # Virtual temperature factor
ONE_MINUS_EPSILON: float = 1.0 - REPSILON
GRCP: float = G / CP  # Dry adiabatic lapse rate g / cp (K m-1)
RV: float = R_DRY / REPSILON  # Gas constant for water vapour (J kg-1 K-1)

# ---------------------------------------------------------------------------
# Water & ice constants (water_constants_mod_jls.F90)
# ---------------------------------------------------------------------------
TFS: float = 271.35  # Sea water freezing temperature (K)
TM: float = 273.15  # Fresh water freezing / ice melting temperature (K)
ZERODEGC: float = 273.15  # 0 deg C in Kelvin (K)
RHO_WATER: float = 1000.0  # Density of pure liquid water (kg m-3)
RHO_SEA: float = 1026.0  # Density of sea water (kg m-3)
RHO_ICE: float = 917.0  # Density of pure ice (kg m-3)
LC: float = 2.501e6  # Latent heat of condensation at 0 deg C (J kg-1)
LF: float = 0.334e6  # Latent heat of fusion at 0 deg C (J kg-1)
LS: float = LC + LF  # Latent heat of sublimation (J kg-1)
HCAPV: float = 1850.0  # Specific heat capacity of water vapour (J kg-1 K-1)
HCAPW: float = 4180.0  # Specific heat capacity of liquid water (J kg-1 K-1)
HCAPI: float = 2100.0  # Specific heat capacity of ice (J kg-1 K-1)
DPSIDT: float = 114.3  # Rate of change of ice potential with temperature (m K-1)

# ---------------------------------------------------------------------------
# Radiation, thermodynamic & carbon constants
# ---------------------------------------------------------------------------
SBCON: float = 5.67e-8  # Stefan-Boltzmann constant (W m-2 K-4) (csigma_mod.F90)
RMOL: float = 8.314  # Universal molar gas constant (J K-1 mol-1) (c_rmol_mod.F90)
PI: float = math.pi
RSEC_PER_HOUR: float = 3600.0
RSEC_PER_DAY: float = 86400.0

# Carbon cycle constants (ccarbon_mod.F90)
M_AIR: float = 28.966  # Molecular weight of dry air (g mol-1)
EPCO2: float = 1.5194  # Ratio molecular weights CO2 / dry air (-)
M_WATER: float = 18.01528  # Molecular weight of H2O (g mol-1)
M_CO2: float = M_AIR * EPCO2
M_CARBON: float = 12.0  # Molecular weight of C (g mol-1)
CCONU: float = 12.0e-3  # kg C per mol CO2 (sf_stom_jls_mod.F90)
EPO2: float = 1.106  # Ratio molecular weights O2 / dry air (-)
CONPAR: float = 2.19e5  # Conversion from mol photons s-1 to W for PAR (J mol-1)

# ---------------------------------------------------------------------------
# Surface & photosynthesis constants (jules_surface_mod.F90, c_surf_mod.F90)
# ---------------------------------------------------------------------------
RI_CRIT: float = 0.5  # Critical Richardson number (c_surf_mod.F90)
RI_M: float = 10.0  # Maximum Richardson number (jules_surface_mod.F90)
RATIO_CO2_H2O: float = 1.6  # Ratio of leaf resistance for CO2 to H2O
RATIO_O3_H2O: float = 1.67  # Ratio of leaf resistance for O3 to H2O
O2_MMR: float = 0.23  # Atmospheric mass mixing ratio of O2 (kg O2 / kg air)
CMASS: float = 0.40  # Fraction of leaf dry matter that is carbon

# Monin-Obukhov / Beljaars-Holtslag (1991) stability parameters (jules_surface_mod.F90)
BH_A: float = 1.0
BH_B: float = 2.0 / 3.0
BH_C: float = 5.0
BH_D: float = 0.35
BH_C_OVER_D: float = BH_C / BH_D
MO_N_ITS: int = 5
MO_BETA: float = 0.08
MIN_WIND: float = 1.0e-3
MIN_USTAR: float = MIN_WIND / 50.0

# Collatz photosynthesis defaults (loobos_gl4 / jules_surface_mod.F90)
BETA1_DEFAULT: float = 0.83
BETA2_DEFAULT: float = 0.93
FWE_C3_DEFAULT: float = 0.5
FWE_C4_DEFAULT: float = 20000.0
HLEAF_DEFAULT: float = 5.7e4  # Specific heat capacity of leaves (J K-1 kgC-1)
HWOOD_DEFAULT: float = 1.1e4  # Specific heat capacity of wood (J K-1 kgC-1)

# ---------------------------------------------------------------------------
# Soil thermal & hydrological constants (jules_soil_mod.F90)
# ---------------------------------------------------------------------------
HCAIR: float = 0.025  # Thermal conductivity of air (W m-1 K-1)
HCICE: float = 2.24  # Thermal conductivity of ice (W m-1 K-1)
HCWAT: float = 0.56  # Thermal conductivity of liquid water (W m-1 K-1)
GAMMA_W: float = 1.0  # Forward implicit weight for soil moisture
GAMMA_T: float = 1.0  # Forward implicit weight for soil temperature
SOIL_HTC_MMAX: int = 3  # Fixed iteration count for soil thermodynamics

# ---------------------------------------------------------------------------
# Snow constants (jules_snow_mod.F90)
# ---------------------------------------------------------------------------
R0_SNOW: float = 50.0  # Fresh snow grain radius (microns)
RMAX_SNOW: float = 2000.0  # Maximum snow grain radius (microns)
SNOW_GGR: tuple[float, float, float] = (0.6, 0.06, 0.23e6)  # Grain growth rates (um^2 s-1)
AMAX_SNOW: tuple[float, float] = (0.98, 0.70)  # Fresh snow max albedo (VIS, NIR)
SNOW_HCON: float = 0.265  # Default snow thermal conductivity for bulk scheme (W m-1 K-1)
RHO_SNOW_CONST: float = 250.0  # Constant snow density for zero-layer scheme (kg m-3)
RHO_SNOW_FRESH: float = 109.0  # Fresh snow density for multi-layer scheme (kg m-3)
MASKD: float = 50.0  # Snow masking depth parameter (m-1)
DTLAND: float = 2.0  # Temperature range below TM for diagnostic snow albedo (K)
KLAND_NUMERATOR: float = 0.3
KLAND: float = KLAND_NUMERATOR / DTLAND
TCLAND: float = TM - DTLAND
SNOW_LIQ_CAP_FRAC: float = 0.05  # Liquid water holding capacity of snow (s_r)
