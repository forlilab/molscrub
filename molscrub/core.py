import multiprocessing


# IMPORTANT RESOURCES, INVESTIGATE
# https://sefiks.com/2021/07/05/handling-hang-in-python-multiprocessing/
# https://pythonspeed.com/articles/python-multiprocessing/ (alterantive to fork() )

import random

from rdkit import Chem
from rdkit.Chem import AllChem

from .geometry import find_best_conformer

from .protonate import AcidBaseConjugator
from .protonate import Tautomerizer
from .common import UniqueMoleculeContainer
from .openff_toolkit import EspalomaMinimizer
from .openff_toolkit import EspalomaCharger, NaglCharger
from .geometry import gen3d
from .protonate import enumerate_stereoisomers

import joblib
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


# handle pka model downloading.
# Models are <name>.joblib files in the models/ directory of the pkaPrediction
# repository (e.g. etr1.joblib, etr2.joblib). Each one is downloaded once and
# cached in $HOME/.cache/molscrub/ under the same file name.
MODEL_BASE_URL = "https://github.com/forlilab/pkaPrediction/raw/refs/heads/main/models/"
DEFAULT_MODEL = "etr2"

CACHE_DIR = Path.home() / ".cache" / "molscrub"


def model_filename(model_name=DEFAULT_MODEL):
    """
    File name of a model: "etr1" or "etr1.joblib" -> "etr1.joblib".
    Only plain file names are accepted (no directories), as the name is
    used both in the download URL and in the cache path.
    """
    name = str(model_name).strip()
    if not name.endswith(".joblib"):
        name += ".joblib"
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
        raise ValueError(
            f"invalid pKa model name {model_name!r}: expected a file name "
            "such as 'etr1' or 'etr1.joblib'")
    return name


def model_path(model_name=DEFAULT_MODEL):
    """Location of a model in the cache directory."""
    return CACHE_DIR / model_filename(model_name)


def model_url(model_name=DEFAULT_MODEL):
    """Download URL of a model."""
    return MODEL_BASE_URL + model_filename(model_name)


def download_model(model_name=DEFAULT_MODEL):
    """
    Download pKa model `model_name` and store it in the cache directory
    `$HOME/.cache/molscrub`. Returns the path of the cached file.
    """
    url = model_url(model_name)
    path = model_path(model_name)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print(f"Downloading pKa ML model {path.name} (one time only) from:")
    print(url)
    print(f"This will be saved in {CACHE_DIR}")
    print()

    # download next to the final file and rename it when complete, so an
    # interrupted or failed download never leaves a partial model in the cache
    fd, tmp_name = tempfile.mkstemp(dir=CACHE_DIR, prefix=path.name, suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp_name)
    except urllib.error.HTTPError as err:
        Path(tmp_name).unlink(missing_ok=True)
        if err.code == 404:
            raise FileNotFoundError(
                f"pKa model {path.name!r} not found at {url}") from err
        raise
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    os.replace(tmp_name, path)
    return path


def verify_model(model_name=DEFAULT_MODEL):
    """
    Check if model `model_name` is in the cache directory. If not, download it.
    Returns the path of the cached file.
    """
    path = model_path(model_name)
    if not path.exists():
        return download_model(model_name)
    print()
    print("pKa ML model found: ", path)
    print("download skipped")
    print()
    return path


def load_model(model_name=DEFAULT_MODEL):
    """
    Load and return pKa model `model_name` (e.g. "etr1", "etr2" or
    "etr2.joblib"). Downloads it into the cache directory if it is not
    there yet.
    """
    print("jani debug model name", model_name)
    return joblib.load(verify_model(model_name))


class Scrub:

    def __init__(
        self,
        ph_low=7.4,
        ph_high=None,
        pka_fname=None,
        pka_model="rules",
        model_file=None,
        tauto_fname=None,
        skip_acidbase=False,
        skip_tautomers=False,
        do_stereoisomers=False,
        skip_ringfix=False,
        skip_amineflip=False,
        skip_gen3d=False,
        template=None,
        template_smarts=None,
        do_gen2d=False,
        max_ff_iter=400,
        skip_etkdg=False,
        num_internal_confs=3,
        min_output_confs=1,
        etkdg_rng_seed=None,
        use_random_coords=False,
        ff="mmff94s",
        ring_minimize=False,
        energy_threshold=0.5,
        keep_all_frags=False,
        charge_model=None,
        debug=False,
        num_etkdg_attempts=1,
    ):
        
        # this is needed if using API instead of CLI
        if pka_model != "rules" and model_file == None:
            model_file = load_model(pka_model)

        if pka_fname is None:
            self.acid_base_conjugator = AcidBaseConjugator.from_default_data_files(model=model_file)
        else:
            reactions = AcidBaseConjugator.parse_reaction_file(pka_fname)
            self.acid_base_conjugator = AcidBaseConjugator(reactions)
        if tauto_fname is None:
            self.tautomerizer = Tautomerizer.from_default_data_files()
        else:
            reactions, keepmax_smarts = Tautomerizer.parse_tautomers_config_file(tauto_fname)
            self.tautomerizer = Tautomerizer(reactions, keepmax_smarts)
        self.ph_low = ph_low
        if ph_high is None:
            ph_high = ph_low
        self.ph_high = ph_high
        self.do_acidbase = not skip_acidbase
        self.pka_model = pka_model
        self.model_file = model_file
        self.do_tautomers = not skip_tautomers
        self.do_stereoisomers=do_stereoisomers
        self.skip_ringfix = (
            skip_ringfix  # not avoiding negative to pass directly to gen3d
        )
        self.skip_amineflip = skip_amineflip
        self.ring_minimize = ring_minimize
        self.skip_etkdg = skip_etkdg
        self.energy_threshold = energy_threshold
        self.do_gen3d = not skip_gen3d
        self.template = template
        self.template_smarts = template_smarts
        self.do_gen2d = do_gen2d
        self.max_ff_iter = max_ff_iter
        self.num_internal_confs = num_internal_confs
        if min_output_confs < 1:
            raise ValueError(f"min_output_confs must be greater than zero. Consider skip_gen3d=True instead.")
        self.min_output_confs = min_output_confs
        self.etkdg_rng_seed = (
            etkdg_rng_seed if etkdg_rng_seed else random.randint(0, 1000000)
        )
        self.use_random_coords = use_random_coords
        self.ff = ff
        self.keep_all_frags = keep_all_frags
        self.charge_model = charge_model
        self.debug = debug
        self.num_etkdg_attempts = num_etkdg_attempts

        if ff == "espaloma":
            self.espaloma = EspalomaMinimizer()
        else:
            self.espaloma = None

        if charge_model == "espaloma":
            self.charger = EspalomaCharger()
        elif charge_model == "nagl":
            self.charger = NaglCharger()
        elif charge_model is None:
            self.charger = None
        else:
            raise ValueError(f"{charge_model=} not supported")

    def __call__(self, input_mol: Chem.Mol) -> Chem.Mol:
        """
        the main scrubbing function, produces a list
        of scrubbed molecules
        """

        #check for fragments and keep the largest. 
        frags = Chem.GetMolFrags(input_mol, asMols=True)
        if len(frags) > 1 and not self.keep_all_frags:
            if input_mol.HasProp("_Name") and input_mol.GetProp("_Name"):
                name = input_mol.GetProp("_Name") 
                print(f"Molecule {name} contains {len(frags)} fragments")
            else:
                print(f"Unnamed molecule contains {len(frags)} fragments")
            print("Only the largest fragment will be processed")
            input_mol = max(frags, key=lambda x: x.GetNumAtoms())

        ref_mol = Chem.Mol(input_mol) # keep a copy of the original mol
        input_mol = Chem.RemoveHs(input_mol)
        pool = [input_mol]

        if self.do_acidbase:
            molset = UniqueMoleculeContainer()
            for mol in pool:
                for mol_out in self.acid_base_conjugator(
                    mol, self.ph_low, self.ph_high
                ):
                    molset.add(mol_out)
            pool = list(molset)

        if self.do_tautomers:
            molset = UniqueMoleculeContainer()
            for mol in pool:
                for mol_out in self.tautomerizer(mol):
                    molset.add(mol_out)
            pool = list(molset)

        if self.do_stereoisomers:
            # make a copy of the mols in pool to max sure we are properly detecting unenumerated chiral centers
            p = Chem.SmilesParserParams()
            p.removeHs=False
            tmp_pool = []
            for mol in pool:
                props = mol.GetPropsAsDict(includePrivate=True)
                mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
                for prop, v in props.items():
                    mol.SetProp(prop, v)
                tmp_pool.append(mol)
            pool = tmp_pool
            # done with RDKit nonsense, do the actual enumeration
            molset = UniqueMoleculeContainer()
            for mol in pool:
                for mol_out in enumerate_stereoisomers(mol, debug=self.debug):
                    molset.add(mol_out)
            pool = list(molset)

        if self.do_gen3d:
            output_mol_list = []
            
            if self.skip_etkdg:
                from .geometry import copy_mcs_coordinates
                # constrained embedding from input mol
                print("skip_etkdg choosen, using constrained embedding with reference coordinates.")
                pool = copy_mcs_coordinates(ref_mol, pool)

            for mol in pool:
                confs = []
                loop_count = 0
                while len(confs) < self.min_output_confs:
                    loop_count += 1
                    mol_out = None
                    last_exc = None
                    try:
                        mol_out = gen3d(
                            mol,
                            skip_ringfix=self.skip_ringfix,
                            max_ff_iter=self.max_ff_iter,
                            skip_etkdg=self.skip_etkdg,
                            etkdg_rng_seed=self.etkdg_rng_seed + loop_count if self.etkdg_rng_seed != -1 else -1,
                            use_random_coords=self.use_random_coords,
                            num_internal_confs=self.num_internal_confs,
                            ff=self.ff,
                            espaloma=self.espaloma,
                            template=self.template,
                            template_smarts=self.template_smarts,
                            ring_minimize=self.ring_minimize,
                            energy_threshold=self.energy_threshold,
                            debug=self.debug,
                            num_etkdg_attempts = self.num_etkdg_attempts, 
                            skip_amineflip=self.skip_amineflip
                        )
                    except Exception as e:
                        last_exc = e

                    if mol_out is None:
                        raise last_exc
                    confs += [conf for conf in mol_out.GetConformers()]
                mol_out = Chem.Mol(mol_out)  # got MemoryError without this
                mol_out.RemoveAllConformers()
                for conf in confs:
                    mol_out.AddConformer(conf, assignId=True)
                output_mol_list.append(mol_out)
        elif self.do_gen2d:  # useful to write SD files
            output_mol_list = []
            for mol in pool:
                AllChem.Compute2DCoords(mol)
                output_mol_list.append(mol)
        else:
            output_mol_list = pool


        if self.charge_model is not None:
            output_mol_list = list(map(self.charger.mol_with_charges, output_mol_list))

        return output_mol_list

    def scrub_and_catch_errors(self, input_mol):
        log = {}
        if input_mol is None:
            log["input_mol_none"] = True
            isomer_list_if_ok_else_input = []
            return isomer_list_if_ok_else_input, log
        log["input_mol_none"] = False
        try:
            isomer_list_if_ok_else_input = self(input_mol)
        except Exception as e:
            log["exception"] = e
            isomer_list_if_ok_else_input = input_mol
            if self.debug:
                raise e
        return isomer_list_if_ok_else_input, log