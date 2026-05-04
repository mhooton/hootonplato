"""
plato_lops2.py
==============
Query PLATO LOPS2 camera coverage and PIC classification for targets.

Two main entry points:

    classify_target(gaia_dr2_id)
        Classify a single target by Gaia DR2 source ID.

    classify_targets(target_list)
        Classify a list of targets from a pipe-delimited file or DataFrame.

Both return the PLATO category, ncam count, PIC name, PlatoMag, and P-sample
membership for each target.

Classification categories (in priority order)
---------------------------------------------
    "tPIC Prime Sample"     PICmainSourceFlagBOL bit 0 (=1)
    "tPIC"                  PICmainSourceFlagBOL bit 2 (=4), not Prime Sample
    "scvPIC"                PICmainSourceFlagBOL bit 5 (=32)
    "fgPIC"                 PICmainSourceFlagBOL bit 3 (=8)
    "cPIC"                  PICmainSourceFlagBOL bit 4 (=16)
    "in LOPS2, not in PIC"  not in PAX query results, but ncam > 0
    "not in LOPS2"          ncam == 0

For tPIC and tPIC Prime Sample targets, p_samples lists which PLATO stellar
samples the target belongs to (P1, P2, P4, P5, planet host), decoded from
tPICsourceFlagNCAM_BOL.

Flag definitions
----------------
PICmainSourceFlagBOL bitmask (Montalto et al. 2026):
    bit 0  =  1  Prime Sample
    bit 1  =  2  Proprietary Sample (null until after launch)
    bit 2  =  4  tPIC
    bit 3  =  8  fgPIC
    bit 4  = 16  cPIC
    bit 5  = 32  scvPIC
    bit 6  = 64  colour sample (ignored here)

tPICsourceFlagNCAM_BOL bitmask:
    bit 0  =  1  P1
    bit 1  =  2  P2
    bit 2  =  4  P5
    bit 3  =  8  P4
    bit 4  = 16  confirmed/candidate planet host
    bit 5  = 32  Prime Sample
    bit 6  = 64  Proprietary Sample (null until after launch)

Data sources
------------
- LOPS2 HEALPix footprint: Nascimbeni et al. 2025, A&A 694 A313
  https://zenodo.org/records/14720127
- PIC catalogue: Montalto et al. 2026 (tPIC), via ESA PAX archive
  https://pax.esac.esa.int/plato
- Gaia DR2->DR3 crossmatch: gaiadr3.dr2_neighbourhood via astroquery.gaia

Requirements
------------
    pip install astropy healpy numpy matplotlib pandas astroquery
"""

import os
import numpy as np
import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────

_DEFAULT_FITS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "lops2_healpix9_footprint.fits")
_ZENODO_URL   = ("https://zenodo.org/records/14720127/files/"
                 "lops2_healpix9_footprint.fits")
_NSIDE        = 512

# PICmainSourceFlagBOL bit definitions
_BIT_PRIME    = 1
_BIT_PROPR    = 2
_BIT_TPIC     = 4
_BIT_FGPIC    = 8
_BIT_CPIC     = 16
_BIT_SCVPIC   = 32

# tPICsourceFlagNCAM_BOL bit definitions
_BIT_P1       = 1
_BIT_P2       = 2
_BIT_P5       = 4
_BIT_P4       = 8
_BIT_PLANET   = 16

# Priority-ordered classification rules: (label, bitmask_to_test)
_CATEGORY_PRIORITY = [
    ("tPIC Prime Sample", _BIT_PRIME),
    ("tPIC",              _BIT_TPIC),
    ("scvPIC",            _BIT_SCVPIC),
    ("fgPIC",             _BIT_FGPIC),
    ("cPIC",              _BIT_CPIC),
]


# ══════════════════════════════════════════════════════════════════════════════
# HEALPix footprint — ncam lookup
# ══════════════════════════════════════════════════════════════════════════════

_ncam_map = None


def download_footprint(dest: str = _DEFAULT_FITS) -> str:
    """Download lops2_healpix9_footprint.fits from Zenodo if not present."""
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"Footprint already present at: {dest}")
        return dest
    import urllib.request
    print("Downloading LOPS2 HEALPix footprint from Zenodo...")
    print(f"  URL : {_ZENODO_URL}")
    urllib.request.urlretrieve(_ZENODO_URL, dest)
    print(f"  Done ({os.path.getsize(dest)/1e6:.1f} MB)")
    return dest


def _load_map(fits_path: str = _DEFAULT_FITS) -> np.ndarray:
    from astropy.io import fits as afits
    with afits.open(fits_path) as hdul:
        data     = hdul[1].data
        colnames = [c.name.lower() for c in hdul[1].columns]
        pix_col  = next((c for c in ['hpix9', 'hpx', 'hpxid', 'pixel', 'ipix']
                         if c in colnames), hdul[1].columns[0].name.lower())
        ncam_col = next((c for c in ['ncam', 'n_cam', 'ncams']
                         if c in colnames), hdul[1].columns[-1].name.lower())
        pixels = data[pix_col].astype(np.int64)
        ncams  = data[ncam_col].astype(np.int16)

    ncam_map = np.zeros(12 * _NSIDE * _NSIDE, dtype=np.int16)
    ncam_map[pixels] = ncams
    return ncam_map


def _ensure_map(fits_path: str = _DEFAULT_FITS) -> None:
    global _ncam_map
    if _ncam_map is None:
        if not (os.path.exists(fits_path) and os.path.getsize(fits_path) > 1000):
            raise FileNotFoundError(
                f"Footprint file not found at '{fits_path}'.\n"
                "Run download_footprint() first.")
        print("Loading LOPS2 HEALPix footprint...")
        _ncam_map = _load_map(fits_path)
        print(f"  Loaded ({np.sum(_ncam_map > 0):,} non-zero pixels)")


def query_ncam(ra, dec, fits_path: str = _DEFAULT_FITS):
    """
    Return the number of PLATO cameras observing position(s) (RA, Dec).

    Parameters
    ----------
    ra, dec : float or array-like
        ICRS coordinates in degrees.

    Returns
    -------
    int or np.ndarray
        Number of NCAMs (0, 6, 12, 18, or 24). 0 = outside LOPS2.
    """
    import healpy as hp
    _ensure_map(fits_path)

    ra  = np.asarray(ra,  dtype=float)
    dec = np.asarray(dec, dtype=float)
    scalar = ra.ndim == 0

    theta  = np.radians(90.0 - dec.ravel())
    phi    = np.radians(ra.ravel())
    pixels = hp.ang2pix(_NSIDE, theta, phi, nest=True)
    result = _ncam_map[pixels]
    return int(result[0]) if scalar else result


# ══════════════════════════════════════════════════════════════════════════════
# Gaia DR2 -> DR3 crossmatch
# ══════════════════════════════════════════════════════════════════════════════

def _crossmatch_dr2_to_dr3(dr2_ids: list) -> pd.DataFrame:
    """
    Resolve a list of Gaia DR2 source IDs to DR3 source IDs via the
    gaiadr3.dr2_neighbourhood table.

    Returns a DataFrame with columns:
        dr2_source_id, dr3_source_id, angular_distance, crossmatch_ambiguous

    For targets with multiple DR3 matches the closest is used and
    crossmatch_ambiguous is True. Unmatched targets are absent from the result.
    """
    from astroquery.gaia import Gaia

    ids_str = ", ".join(str(i) for i in dr2_ids)
    query = f"""
        SELECT
            n.dr2_source_id,
            n.dr3_source_id,
            n.angular_distance
        FROM gaiadr3.dr2_neighbourhood AS n
        WHERE n.dr2_source_id IN ({ids_str})
        ORDER BY n.dr2_source_id, n.angular_distance ASC
    """

    print(f"Crossmatching {len(dr2_ids)} DR2 IDs to DR3 via Gaia TAP...")
    job   = Gaia.launch_job(query)
    # Convert source ID columns to int64 on the astropy Table *before*
    # calling to_pandas(), to avoid float64 precision loss on 64-bit IDs.
    table = job.get_results()
    for col in ('dr2_source_id', 'dr3_source_id'):
        if col in table.colnames:
            table[col] = table[col].astype('int64')
    result = table.to_pandas()
    result['dr2_source_id'] = result['dr2_source_id'].astype('Int64')
    result['dr3_source_id'] = result['dr3_source_id'].astype('Int64')

    if result.empty:
        print("  Warning: no DR3 matches found.")
        return pd.DataFrame(columns=['dr2_source_id', 'dr3_source_id',
                                     'angular_distance', 'crossmatch_ambiguous'])

    counts = result.groupby('dr2_source_id')['dr3_source_id'].count()
    best   = result.groupby('dr2_source_id').first().reset_index()
    best['crossmatch_ambiguous'] = best['dr2_source_id'].map(counts > 1)

    n_ambig = best['crossmatch_ambiguous'].sum()
    n_miss  = len(dr2_ids) - len(best)
    print(f"  Matched {len(best)}/{len(dr2_ids)} "
          f"({n_ambig} ambiguous, {n_miss} unmatched)")

    return best[['dr2_source_id', 'dr3_source_id',
                 'angular_distance', 'crossmatch_ambiguous']]


# ══════════════════════════════════════════════════════════════════════════════
# PAX query
# ══════════════════════════════════════════════════════════════════════════════

def _query_pax(dr3_ids: list) -> pd.DataFrame:
    """
    Query the PLATO PAX archive for a list of Gaia DR3 source IDs.

    Uses a bulk ADQL query on pic_go.pic_target_go via the TAP service.
    Falls back to individual queries if the bulk query fails.

    Returns a DataFrame with columns:
        dr3_source_id, pic_name, plato_mag, main_flag, source_flag, ncam_pic
    """
    from astroquery.esa.plato import PlatoClass
    plato  = PlatoClass()
    names  = [f"Gaia DR3 {i}" for i in dr3_ids]
    ids_str = ", ".join(f"'Gaia DR3 {i}'" for i in dr3_ids)

    query = f"""
        SELECT
            "StarName",
            "PICname",
            "PICmainSourceFlagBOL",
            "tPICsourceFlagNCAM_BOL",
            "BOLnCameraObsNCAM_T",
            "PlatoMagNCAM"
        FROM pic_go.pic_target_go
        WHERE "StarName" IN ({ids_str})
    """

    print(f"Querying PAX for {len(names)} DR3 targets...")
    result = pd.DataFrame()

    try:
        # Try to access the underlying TAP service directly for a bulk query.
        # The attribute path varies by astroquery version.
        tap_service = getattr(plato, '_tap', None) or getattr(plato, 'tap', None)
        if tap_service is None:
            raise AttributeError("Cannot locate TAP service on PlatoClass")
        # Some versions wrap it one level deeper
        if hasattr(tap_service, 'tap'):
            tap_service = tap_service.tap
        job    = tap_service.run_sync(query)
        result = job.to_table().to_pandas()
        # Strip surrounding quotes from column names
        result.columns = result.columns.str.strip('"')
    except Exception as e:
        print(f"  Bulk TAP query failed ({e}), falling back to individual queries...")
        rows = []
        for name in names:
            try:
                r = plato.search_pic_target_go(target_name=name)
                if r is not None and len(r) > 0:
                    row = r.to_pandas().iloc[0]
                    # Column names come back with surrounding quotes e.g. '"PICname"'
                    # Strip them for robust lookup
                    row.index = row.index.str.strip('"')
                    rows.append({
                        'StarName':               name,
                        'PICname':                row.get('PICname'),
                        'PICmainSourceFlagBOL':   row.get('PICmainSourceFlagBOL'),
                        'tPICsourceFlagNCAM_BOL': row.get('tPICsourceFlagNCAM_BOL'),
                        'BOLnCameraObsNCAM_T':    row.get('BOLnCameraObsNCAM_T'),
                        'PlatoMagNCAM':           row.get('PlatoMagNCAM'),
                    })
            except Exception:
                pass
        if rows:
            result = pd.DataFrame(rows)

    if result.empty:
        print("  No PAX matches found.")
        return pd.DataFrame()

    print(f"  Found {len(result)} PAX matches.")

    result = result.rename(columns={
        'StarName':               'star_name',
        'PICname':                'pic_id',
        'PICmainSourceFlagBOL':   'main_flag',
        'tPICsourceFlagNCAM_BOL': 'source_flag',
        'BOLnCameraObsNCAM_T':    'ncam_pic',
        'PlatoMagNCAM':           'plato_mag',
    })

    # Strip "PIC " prefix and convert to integer
    result['pic_id'] = (result['pic_id']
                        .str.replace('PIC ', '', regex=False)
                        .astype('Int64'))

    # Parse dr3_source_id directly from the string — never via float
    result['dr3_source_id'] = (result['star_name']
                               .str.replace('Gaia DR3 ', '', regex=False)
                               .str.strip()
                               .apply(lambda x: int(x) if pd.notna(x) and x != '' else pd.NA)
                               .astype('Int64'))

    return result[['dr3_source_id', 'pic_id', 'plato_mag',
                   'main_flag', 'source_flag', 'ncam_pic']]


# ══════════════════════════════════════════════════════════════════════════════
# Classification helpers
# ══════════════════════════════════════════════════════════════════════════════

def _decode_category(main_flag) -> str:
    """Decode PICmainSourceFlagBOL into the highest-priority category string."""
    if pd.isna(main_flag):
        return "in LOPS2, not in PIC"
    main_flag = int(main_flag)
    for label, bit in _CATEGORY_PRIORITY:
        if main_flag & bit:
            return label
    return "in LOPS2, not in PIC"


def _decode_p_samples(source_flag):
    """Decode tPICsourceFlagNCAM_BOL into a comma-separated string of P-samples."""
    if pd.isna(source_flag):
        return None
    source_flag = int(source_flag)
    samples = []
    if source_flag & _BIT_P1:     samples.append("P1")
    if source_flag & _BIT_P2:     samples.append("P2")
    if source_flag & _BIT_P4:     samples.append("P4")
    if source_flag & _BIT_P5:     samples.append("P5")
    if source_flag & _BIT_PLANET: samples.append("planet host")
    return ",".join(samples) if samples else None


def _is_tpic(category: str) -> bool:
    return category in ("tPIC Prime Sample", "tPIC")


# ══════════════════════════════════════════════════════════════════════════════
# File reader
# ══════════════════════════════════════════════════════════════════════════════

def _read_pipe_delimited(path: str) -> pd.DataFrame:
    """
    Read a pipe-delimited SPECULOOS-format target list:

        | OBJECT | RA | DEC | EXPTIME | FILTER | GAIA_ID | ... |

    Strips whitespace from column names and values.
    Replaces empty strings and '--' with NaN.

    Key behaviours:
    - Only the leading and trailing empty fields (from the pipe borders) are
      dropped; empty fields in the middle of a row are preserved so that
      column alignment is maintained even when optional fields (e.g. FILTER)
      are blank.
    - GAIA_ID is parsed directly from the raw string to avoid float64
      precision loss on 64-bit integers.
    """
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.strip().startswith('#')]

    def parse_row(line):
        parts = [p.strip() for p in line.split('|')]
        # Drop only the leading and trailing empty strings (the pipe borders)
        if parts and parts[0] == '':
            parts = parts[1:]
        if parts and parts[-1] == '':
            parts = parts[:-1]
        return parts

    rows = [parse_row(l) for l in lines]

    if not rows:
        raise ValueError(f"No data found in {path}")

    header = rows[0]
    n_cols = len(header)

    # Pad/truncate data rows to header width
    data = []
    for row in rows[1:]:
        if len(row) < n_cols:
            row = row + [''] * (n_cols - len(row))
        elif len(row) > n_cols:
            row = row[:n_cols]
        data.append(row)

    df = pd.DataFrame(data, columns=header)
    df = df.replace({'': np.nan, '--': np.nan})

    # Parse GAIA_ID directly from the string value to avoid float64 precision
    # loss — never let it pass through a float conversion.
    if 'GAIA_ID' in df.columns:
        def _safe_int(val):
            if pd.isna(val):
                return pd.NA
            try:
                return int(str(val).strip().split('.')[0])
            except (ValueError, TypeError):
                return pd.NA
        df['GAIA_ID'] = df['GAIA_ID'].apply(_safe_int).astype('Int64')

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def classify_target(gaia_dr2_id: int,
                    fits_path: str = _DEFAULT_FITS) -> dict:
    """
    Classify a single target by Gaia DR2 source ID.

    Parameters
    ----------
    gaia_dr2_id : int
        Gaia DR2 source ID.
    fits_path : str
        Path to lops2_healpix9_footprint.fits.

    Returns
    -------
    dict with keys:
        gaia_dr2_id            : int
        gaia_dr3_id            : int or None
        ncam                   : int   (0 = outside LOPS2)
        category               : str   (one of the seven categories)
        p_samples              : list or None  (tPIC targets only)
        pic_name               : str or None
        plato_mag              : float or None
        crossmatch_ambiguous   : bool
    """
    df  = classify_targets(pd.DataFrame({'GAIA_ID': [gaia_dr2_id]}),
                           fits_path=fits_path)
    row = df.iloc[0]
    return {
        'gaia_dr2_id':          int(row['GAIA_ID']),
        'gaia_dr3_id':          (None if pd.isna(row.get('gaia_dr3_id', np.nan))
                                 else int(row['gaia_dr3_id'])),
        'ncam':                 int(row['ncam']),
        'category':             row['category'],
        'p_samples':            row['p_samples'],
        'pic_id':             row.get('pic_id'),
        'plato_mag':            (None if pd.isna(row.get('plato_mag', np.nan))
                                 else float(row['plato_mag'])),
        'crossmatch_ambiguous': bool(row.get('crossmatch_ambiguous', False)),
    }


def classify_targets(target_list,
                     fits_path: str = _DEFAULT_FITS) -> pd.DataFrame:
    """
    Classify a list of targets from a pipe-delimited file or DataFrame.

    Parameters
    ----------
    target_list : str or pd.DataFrame
        Path to a pipe-delimited file with a GAIA_ID column, or a DataFrame
        that already has a GAIA_ID column. If RA and DEC columns are present
        they are used for the HEALPix ncam lookup; otherwise ncam defaults to 0
        for targets not found in the PAX catalogue.
    fits_path : str
        Path to lops2_healpix9_footprint.fits.

    Returns
    -------
    pd.DataFrame
        Original columns plus:
            gaia_dr3_id            : int64  (NaN if unmatched)
            ncam                   : int    (0 = outside LOPS2)
            category               : str
            p_samples              : list or None
            pic_name               : str or None
            plato_mag              : float or None
            crossmatch_ambiguous   : bool
    """
    # ── Load input ─────────────────────────────────────────────────────────────
    if isinstance(target_list, str):
        df = _read_pipe_delimited(target_list)
    else:
        df = target_list.copy()

    if 'GAIA_ID' not in df.columns:
        raise ValueError("Input must contain a 'GAIA_ID' column.")

    df['GAIA_ID'] = pd.to_numeric(df['GAIA_ID'], errors='coerce').astype('Int64')
    valid = df['GAIA_ID'].notna()
    if (~valid).any():
        print(f"Warning: {(~valid).sum()} rows have missing/invalid GAIA_ID.")

    # Initialise output columns
    df['gaia_dr3_id']          = np.nan
    df['ncam']                 = 0
    df['category']             = 'not in LOPS2'
    df['p_samples']            = None
    df['pic_id']             = None
    df['plato_mag']            = np.nan
    df['crossmatch_ambiguous'] = False

    if not valid.any():
        return df

    dr2_ids = df.loc[valid, 'GAIA_ID'].astype(np.int64).tolist()

    # ── Step 1: ncam lookup via HEALPix (uses RA/DEC if available) ─────────────
    if 'RA' in df.columns and 'DEC' in df.columns:
        ra_vals  = pd.to_numeric(df['RA'],  errors='coerce')
        dec_vals = pd.to_numeric(df['DEC'], errors='coerce')
        has_coords = ra_vals.notna() & dec_vals.notna()
        if has_coords.any():
            ncam_vals = query_ncam(ra_vals[has_coords].values,
                                   dec_vals[has_coords].values,
                                   fits_path)
            df.loc[has_coords, 'ncam'] = ncam_vals

    # Assign preliminary category from ncam
    df.loc[df['ncam'] > 0,  'category'] = 'in LOPS2, not in PIC'
    df.loc[df['ncam'] == 0, 'category'] = 'not in LOPS2'

    # ── Step 2: DR2 -> DR3 crossmatch ─────────────────────────────────────────
    xmatch = _crossmatch_dr2_to_dr3(dr2_ids)

    if not xmatch.empty:
        # Rename before merge so column names are final; drop placeholder
        # columns first to avoid _x/_y duplicates
        xmatch = xmatch.rename(columns={
            'dr2_source_id': 'GAIA_ID',
            'dr3_source_id': 'gaia_dr3_id',
        })
        df = df.drop(columns=['gaia_dr3_id', 'crossmatch_ambiguous'])
        df = df.merge(
            xmatch[['GAIA_ID', 'gaia_dr3_id', 'crossmatch_ambiguous']],
            on='GAIA_ID', how='left'
        )
        df['crossmatch_ambiguous'] = df['crossmatch_ambiguous'].fillna(False)
        # Keep gaia_dr3_id as integer (avoid float scientific notation in CSV)
        df['gaia_dr3_id'] = df['gaia_dr3_id'].astype('Int64')

    # ── Step 3: PAX query ──────────────────────────────────────────────────────
    has_dr3 = df['gaia_dr3_id'].notna()
    if not has_dr3.any():
        return df

    dr3_ids = df.loc[has_dr3, 'gaia_dr3_id'].astype(np.int64).tolist()
    pax     = _query_pax(dr3_ids)

    if pax.empty:
        return df

    # Cast both keys to the same nullable integer type before merging
    # to avoid float/int mismatches from NaN initialisation
    df['gaia_dr3_id']    = pd.to_numeric(df['gaia_dr3_id'],    errors='coerce').astype('Int64')
    pax['dr3_source_id'] = pd.to_numeric(pax['dr3_source_id'], errors='coerce').astype('Int64')

    # Drop placeholder columns that were initialised earlier to avoid
    # _x/_y suffix collisions when PAX brings in the real values
    df = df.drop(columns=[c for c in ['pic_id', 'plato_mag', 'p_samples']
                           if c in df.columns])

    df = df.merge(pax, left_on='gaia_dr3_id',
                  right_on='dr3_source_id', how='left')

    # Re-initialise p_samples to None for all rows (will be filled below)
    df['p_samples'] = None

    # Where PAX has an ncam value, prefer it over the HEALPix lookup
    pic_has_ncam = df['ncam_pic'].notna()
    df.loc[pic_has_ncam, 'ncam'] = df.loc[pic_has_ncam, 'ncam_pic'].astype(int)

    # Decode category from PICmainSourceFlagBOL
    in_pic = df['main_flag'].notna()
    df.loc[in_pic, 'category'] = df.loc[in_pic, 'main_flag'].apply(_decode_category)

    # p_samples for tPIC targets
    is_tpic_mask = df['category'].apply(_is_tpic)
    df.loc[is_tpic_mask, 'p_samples'] = (
        df.loc[is_tpic_mask, 'source_flag'].apply(_decode_p_samples))

    # Rename PIC columns
    df = df.rename(columns={
        'pic_id':  'pic_id',
        'plato_mag': 'plato_mag',
    })

    # Drop working columns
    drop_cols = [c for c in ['main_flag', 'source_flag',
                              'ncam_pic', 'dr3_source_id']
                 if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Reorder so PLATO columns appear together at the end
    plato_cols = ['gaia_dr3_id', 'ncam', 'category', 'p_samples',
                  'pic_id', 'plato_mag', 'crossmatch_ambiguous']
    other_cols = [c for c in df.columns if c not in plato_cols]
    df = df[[c for c in other_cols + plato_cols if c in df.columns]]

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Sanity-check plot
# ══════════════════════════════════════════════════════════════════════════════

def plot_coverage(fits_path: str = _DEFAULT_FITS,
                  output: str = "lops2_camera_coverage.png") -> None:
    """Produce a camera-coverage map of LOPS2 in RA/Dec."""
    import healpy as hp
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    _ensure_map(fits_path)

    RA_CENTRE, DEC_CENTRE = 95.31043, -47.88693
    margin, N = 33, 900

    ra_range  = np.linspace(RA_CENTRE  - margin, RA_CENTRE  + margin, N)
    dec_range = np.linspace(DEC_CENTRE - margin, DEC_CENTRE + margin, N)
    RA_GRID, DEC_GRID = np.meshgrid(ra_range, dec_range)

    pixels = hp.ang2pix(_NSIDE,
                        np.radians(90.0 - DEC_GRID.ravel()),
                        np.radians(RA_GRID.ravel()), nest=True)
    COUNTS = _ncam_map[pixels].reshape(N, N)

    pix_deg2 = np.degrees(np.sqrt(hp.nside2pixarea(_NSIDE)))**2
    print("\nArea comparison:")
    for nc, expected in [(6,824),(12,847),(18,153),(24,325)]:
        area = np.sum(_ncam_map == nc) * pix_deg2
        print(f"  {nc:2d} cams: {area:.0f} deg2  (paper: {expected}  "
              f"diff: {area-expected:+.0f})")

    cam_colours = {
        0:  np.array([0.031, 0.047, 0.078, 0.0]),
        6:  np.array([0.051, 0.165, 0.290, 1.0]),
        12: np.array([0.094, 0.376, 0.600, 1.0]),
        18: np.array([0.204, 0.647, 0.851, 1.0]),
        24: np.array([0.882, 0.961, 1.000, 1.0]),
    }
    display = np.zeros((N, N, 4))
    for nc, rgba in cam_colours.items():
        display[COUNTS == nc] = rgba

    fig, ax = plt.subplots(figsize=(11, 10), facecolor='#080c14')
    ax.set_facecolor('#080c14')
    ax.imshow(display, origin='lower',
              extent=[ra_range[0], ra_range[-1], dec_range[0], dec_range[-1]],
              aspect='auto', interpolation='nearest')
    ax.plot(RA_CENTRE, DEC_CENTRE, '+', color='white', ms=16, mew=2.0)
    ax.annotate('LOPS2 field centre',
                xy=(RA_CENTRE, DEC_CENTRE),
                xytext=(RA_CENTRE+5, DEC_CENTRE+4), color='white', fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color='#aaccdd', lw=1.0))
    patches = [mpatches.Patch(facecolor=cam_colours[nc][:3],
                               edgecolor='#aaccdd', lw=0.5,
                               label=f'{nc} cameras  (paper: ~{a} deg2)')
               for nc, a in [(24,325),(18,153),(12,847),(6,824)]]
    leg = ax.legend(handles=patches, loc='upper right', fontsize=9.5,
                    framealpha=0.35, facecolor='#080c14', edgecolor='#4db8e8',
                    labelcolor='white', title='Camera coverage', title_fontsize=9)
    leg.get_title().set_color('#aaccdd')
    ax.text(0.01, 0.01,
            'Source: Nascimbeni et al. 2025, A&A 694 A313\n'
            'Data: zenodo.org/records/14720127  |  HEALPix NSIDE=512',
            transform=ax.transAxes, color='#6688aa', fontsize=7.5,
            va='bottom', style='italic')
    ax.set_xlabel('Right Ascension (deg, ICRS)', color='#aaccdd', fontsize=11)
    ax.set_ylabel('Declination (deg, ICRS)',      color='#aaccdd', fontsize=11)
    ax.set_title('PLATO LOPS2 - Camera Coverage\n'
                 r'$\alpha_0=95.310 deg$, $\delta_0=-47.887 deg$ (Nascimbeni et al. 2025)',
                 color='white', fontsize=12, pad=14)
    ax.tick_params(colors='#aaccdd', labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2a4a6a')
    ax.grid(color='#2a4a6a', alpha=0.4, linestyle='--', linewidth=0.5)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(output, dpi=160, bbox_inches='tight', facecolor='#080c14')
    print(f"\nPlot saved to: {output}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="plato_lops2.py",
        description=(
            "Classify SPECULOOS targets against the PLATO LOPS2 PIC.\n\n"
            "Examples:\n"
            "  # Classify a target list file, save results to CSV:\n"
            "  python plato_lops2.py targets.txt\n\n"
            "  # Classify a target list, write to a specific output file:\n"
            "  python plato_lops2.py targets.txt --output results.csv\n\n"
            "  # Classify a single Gaia DR2 ID:\n"
            "  python plato_lops2.py --id 5856405272135505024\n\n"
            "  # Generate the LOPS2 camera coverage sanity-check plot:\n"
            "  python plato_lops2.py --plot\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "target_file",
        nargs="?",
        metavar="FILE",
        help="Pipe-delimited target list with a GAIA_ID column.",
    )
    parser.add_argument(
        "--id",
        type=int,
        metavar="GAIA_DR2_ID",
        help="Classify a single target by Gaia DR2 source ID.",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="FILE",
        default=None,
        help="Output CSV file for bulk results (default: <input>_plato.csv).",
    )
    parser.add_argument(
        "--fits",
        metavar="FILE",
        default=_DEFAULT_FITS,
        help=f"Path to lops2_healpix9_footprint.fits (default: {_DEFAULT_FITS}).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate the LOPS2 camera coverage sanity-check plot and exit.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the HEALPix footprint file and exit.",
    )
    parser.add_argument(
        "--lops2-only",
        action="store_true",
        dest="lops2_only",
        help="Remove rows classified as 'not in LOPS2' from the output.",
    )

    args = parser.parse_args()

    # ── Ensure footprint is present ────────────────────────────────────────────
    download_footprint(args.fits)

    # ── --download: just download and exit ────────────────────────────────────
    if args.download:
        sys.exit(0)

    # ── --plot: generate coverage map and exit ────────────────────────────────
    if args.plot:
        plot_coverage(fits_path=args.fits)
        sys.exit(0)

    # ── --id: single target ───────────────────────────────────────────────────
    if args.id is not None:
        result = classify_target(args.id, fits_path=args.fits)
        print()
        print(f"  {'Field':<25} Value")
        print(f"  {'-'*50}")
        for k, v in result.items():
            print(f"  {k:<25} {v}")
        sys.exit(0)

    # ── FILE: bulk classification ─────────────────────────────────────────────
    if args.target_file is not None:
        results = classify_targets(args.target_file, fits_path=args.fits)

        # Determine output path
        if args.output:
            out_path = args.output
        else:
            base = os.path.splitext(args.target_file)[0]
            out_path = f"{base}_plato.csv"

        if args.lops2_only:
            n_before = len(results)
            results = results[results['category'] != 'not in LOPS2'].reset_index(drop=True)
            print(f"  --lops2-only: removed {n_before - len(results)} rows not in LOPS2 "
                  f"({len(results)} remaining)")

        results.to_csv(out_path, index=False)
        print(f"\nResults written to: {out_path}")

        # Print a summary
        print(f"\nClassification summary ({len(results)} targets):")
        counts = results['category'].value_counts()
        for cat, n in counts.items():
            print(f"  {n:5d}  {cat}")
        sys.exit(0)

    # ── No arguments: print help ───────────────────────────────────────────────
    parser.print_help()