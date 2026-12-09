#!/usr/bin/env python

import argparse
import shlex
import io
import json
import multiprocessing
from os import linesep
import pathlib

import sys

from molscrub import Scrub
from molscrub import SMIMolSupplierWrapper
from molscrub.core import load_model
from molscrub.storage import read_spreadsheet

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdMolInterchange


Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.MolProps |
                                Chem.PropertyPickleOptions.PrivateProps)
RDLogger.DisableLog("rdApp.*")


try:
    import h5py
    _got_h5py = True
except ImportError as e:
    _h5py_import_error = e
    _got_h5py = False

# tomllib is only available >3.11
try: 
    import tomllib
    _got_tomllib = True
except ModuleNotFoundError as e:
    _tomllib_import_error = e
    _got_tomllib = False


class SDWriter:
    """support Python's `with` statement and always write all conformers"""

    def __init__(self, filename):
        self.filename = filename

    def __enter__(self):
        self.rdkit_sdwriter = Chem.SDWriter(self.filename)
        self.counter_mol_group = 0
        return self

    def __exit__(self, *args):
        self.rdkit_sdwriter.close()

    def write_mols(self, mol_group, add_suffix=False, add_serial_suffix=False):

        add_suffix |= add_serial_suffix
        if add_suffix and len(mol_group) > 0:
            if mol_group[0].HasProp("_Name"):
                name = mol_group[0].GetProp("_Name") # assumes all mols have same name, which they should
            else:
                name = ""
        nr_isomers = len(mol_group)
        serial_suffix = 0
        for i, mol in enumerate(mol_group):
            nr_confs = mol.GetNumConformers()
            for j in range(mol.GetNumConformers()):
                mol.SetProp("ScrubInfo", json.dumps({
                    "isomerGroup": self.counter_mol_group,
                    "isomerId": i,
                    "confId": j,
                    "nr_conformers:":  mol.GetNumConformers(),
                    "nr_isomers:":  nr_isomers,
                }))
                mol.SetProp("MolScrub_args", command_str) # what command was used to run molscrub
                if add_serial_suffix:
                    serial_suffix += 1
                    if nr_isomers > 1 or nr_confs > 1:
                        mol.SetProp("_Name", name + "_%d" % serial_suffix)
                elif add_suffix:
                    if nr_isomers > 1 and nr_confs > 1:
                        suffix = "_i%d-c%d" % (i, j)
                    elif nr_isomers > 1 and nr_confs <= 1:
                        suffix = "_i%d" % i
                    elif nr_isomers <= 1 and nr_confs > 1:
                        suffix = "_c%d" % j
                    else:
                        suffix = ""
                    mol.SetProp("_Name", name + suffix)
                self.rdkit_sdwriter.write(mol, confId=j)
        self.counter_mol_group += 1


class HDF5Writer:

    def __init__(self, filename):
        self.filename = filename

    def __enter__(self):
        self.h5file = h5py.File(self.filename, "w")
        dt = h5py.string_dtype()
        self.mols = self.h5file.create_dataset("mols", (0,), maxshape=(None,), dtype=dt, chunks=True)
        self.group_id = self.h5file.create_dataset("group_id", (0,), maxshape=(None,), dtype="i8", chunks=True)
        self.counter_mol_group = 0
        return self

    def __exit__(self, *args):
        self.h5file.close()

    def write_mols(self, mol_group, add_suffix=False, add_serial_suffix=False):
        nr_isomers = len(isomer_list)
        serial_suffix = 0
        for i, mol in enumerate(mol_group):
            nr_confs = mol.GetNumConformers()
            if add_serial_suffix:
                if nr_isomers > 1 or nr_confs > 1:
                    serial_suffix += 1
                    mol.SetProp("_Name", name + "_%d" % serial_suffix)
            elif add_suffix:
                if mol.HasProp("_Name"):
                    name = mol.GetProp("_Name")
                else:
                    name = ""
                if len(mol_group) > 1:
                    suffix = "_i%d" % len(mol_group)
                else:
                    suffix = ""
                mol.SetProp("_Name", name + suffix)
                mol.SetProp("MolScrub_args", command_str)
            index = self.mols.shape[0]
            self.mols.resize((index + 1, ))
            self.mols[index] = rdMolInterchange.MolToJSON(mol)
            self.group_id.resize((index + 1, ))
            self.group_id[index] = self.counter_mol_group
        self.counter_mol_group += 1


class MolSupplier:
    """wraps other suppliers (e.g. Chem.SDMolSupplier) to change non-integer
        molecule names to integers, and to set rdkit mol names from properties
    """

    def __init__(self, supplier, name_from_prop=None, rename_to_int=False, nr_digits=10, drop_duplicate_names=False):
        self.supplier = supplier
        self.name_from_prop = name_from_prop
        self.rename_to_int = rename_to_int
        self.nr_digits = nr_digits
        self.drop_duplicate_names = drop_duplicate_names
        self.counter_to_names = {}
        self.names = set()
        self.counter = 0
        
    def __iter__(self):
        self.supplier.reset()
        return self

    def __next__(self):
        mol = self.supplier.__next__()
        if mol is None:
            return mol
        if self.name_from_prop:
            name = mol.GetProp(self.name_from_prop)
            mol.SetProp("_Name", name)
        if self.drop_duplicate_names:
            name = mol.GetProp("_Name")
            if name in self.names:
                is_repeated = True
                while is_repeated:
                    mol = self.supplier.__next__()
                    if mol is None:
                        return mol
                    name = mol.GetProp("_Name")
                    is_repeated = name in self.names
            self.names.add(name)
        if self.rename_to_int:
            name = mol.GetProp("_Name")
            newname = self._rename(name)
            mol.SetProp("_Name", newname)
        return mol
        
    def _rename(self, name):
        """rename if name is not an integer, or a sequence of alphabet chars
            followed by an integer."""

        # special case for Enamine's molecules
        if name.startswith("PV-") and name[3:].isdigit():
            return "PV" + name[3:] # remove dash from Enamine's PV-000000000000
        is_good = False
        if name.isalnum():
            # make sure all letters preceed the decimals, no mix
            is_good = True
            num_started = False
            for c in name:
                num_started |= c.isdecimal()
                if num_started and not c.isdecimal():
                    is_good = False
                    break
        if is_good:
            return name
        
        self.counter += 1
        #if name in self.names:
        #    raise RuntimeError("repeated molecule name: %s" % name)
        #self.names[name] = self.counter
        self.counter_to_names[self.counter] = name
        tmp = "RN%0" + "%d" % self.nr_digits + "d"
        return tmp % self.counter


def get_info_str(counter):
    c = counter
    s = ""
    s += "Input molecules supplied: %d\n" % c["supplied"]
    s += "mols processed: %d, skipped by rdkit: %d, failed: %d\n" % (
            c["ok_mols"], c["rdkit_nope"], c["failed"])
    if c["ok_mols"] == 0:
        return s
    s += "nr isomers (tautomers and acid/base conjugates): %d (avg. %.3f per mol)\n" % (
            c["isomers"], c["isomers"]/c["ok_mols"])
    s += "nr conformers:  %d (avg. %.3f per isomer, %.3f per mol)\n" % (
            c["conformers"],
            c["conformers"]/c["isomers"],
            c["conformers"]/c["ok_mols"])
    return s

parser = argparse.ArgumentParser(description="Protonate molecules and add 3D coordinates", 
                                 add_help=False, formatter_class=argparse.RawTextHelpFormatter)

parser.add_argument("input", help="input filename (.sdf/.mol/.smi/.smiles/.cxsmiles/.csv/.xlsx/.cdxml) or SMILES string")

basic = parser.add_argument_group("options")
basic.add_argument("-o", "--out_fname", help="output filename (.sdf/.hdf5)", required=True)
basic.add_argument("--write_failed_mols", help="filename for failed molecules (.sdf)")
basic.add_argument("--name_from_prop", help="set molecule name from RDKit/SDF property")
basic.add_argument("--drop_duplicate_names", help="ignore duplicate molecules based on name field", action="store_true")
basic.add_argument("--ph", help="pH value for acid/base transformations", default=7.4, type=float)
basic.add_argument("--skip_acidbase", help="skip enumeration of acid/base conjugates", action="store_true")
basic.add_argument("--skip_tautomers", help="skip enumeration of tautomers", action="store_true")
basic.add_argument("--skip_ringfix", help="skip fixes of six-member rings", action="store_true")
basic.add_argument("--skip_amineflip", help="skip amine flips for non-ring amines", action="store_true")
basic.add_argument("--skip_gen3d", help="skip generation of 3D coordinates (also skips ring fixes)", action="store_true")
basic.add_argument("--keep_all_frags", help="Keeps all mol fragments (default is to keep largest only)", action="store_true")
basic.add_argument("--column", help="if input is .csv or .xlsx, specify which column contains the SMILES (0-index; default=0)", default=0, type=int)
basic.add_argument("--do_stereoisomers", help="enumerate stereoisomers, including those created by acid/base or tautomerization", action="store_true")
basic.add_argument("--config", help="supply molscrub options via a toml file")

misc = parser.add_argument_group("miscellaneous")
misc.add_argument("--cpu", help="number of processes to run in parallel", default=0, type=int)
misc.add_argument("--debug", help="errors are raised", action="store_true")
misc.add_argument("-h", "--help", help="show this help message and exit", action="help")
misc.add_argument("--wcg", help="make sure mol names and suffixes are integers", action="store_true")
misc.add_argument("--charge_model", help="adds partial charges to output SDF", choices=["espaloma", "nagl"])

acidbase = parser.add_argument_group("acid base enumeration")
acidbase.add_argument("--ph_low", help="low end of pH range (superseeds --ph)", type=float)
acidbase.add_argument("--ph_high", help="high end of pH range (superseeds --ph)", type=float)
acidbase.add_argument("--pka_fname", help="file with SMARTS reactions for acid-base conjugation")
acidbase.add_argument("--tauto_fname", help="file with SMARTS reactions and rules for tautomerism")
acidbase.add_argument("--pka_model", default="rules", choices=["rules", "etr1"],
                      help="method to calculate pka: [\"rules\" (default),\"etr1\"].\n" + 
                      "\"rules\" uses predetermined set of pka reactions for protonation.\n" +
                      "etr1 is an ML model for pKa determination " 
                      )


geom = parser.add_argument_group("3D coordinates")

geom.add_argument("--max_ff_iter", help="maximum number of force field optimization steps", type=int, default=400)
geom.add_argument("--skip_etkdg", help="skip ETKDG conformer generation: use 3D coordinates from input file", action="store_true")
geom.add_argument("--num_internal_confs", help="Number of initial conformers generated by ETKDG (default=3). \nNote that this does not change the number of molecules produced.", type=int, default=3)
geom.add_argument("--min_output_confs", help="Minimum number of output conformers for each protonation/tautomeric state", type=int, default=1)
geom.add_argument("--etkdg_rng_seed", help="seed for random number generator used in ETKDG", type=int)
geom.add_argument("--ff", help="uff, mmff94, mmff94s, espaloma", choices=["uff", "mmff94", "mmff94s","espaloma"], default="mmff94s")
geom.add_argument("--template", help="Template molecule for 3D embedding with constraints")
geom.add_argument("--template_smarts", help="SMARTs patter matching atoms of template and query molecules for 3D embedding")
geom.add_argument("--ring_minimize", help="use FF energy minimization to determine optimal ring conformer", action="store_true")
geom.add_argument("--energy_threshold", help="energy threshold for conformer distinction", default=0.5, type=float)
geom.add_argument("--use_random_coords", help="use random coordinates for more robust (but slightly slower) embedding", action="store_true")
geom.add_argument("--num_etkdg_attempts", help="number of times to retry conformer generation with a different random seed if it fails (default=1)", type=int, default=1)

# parse cli
args = parser.parse_known_args()[0]

# get command string
command_str = shlex.join(sys.argv[1:])

# parse toml
if args.config is not None:
    if not _got_tomllib:
        print("tomllib is only available on Python >= 3.11")
        raise _tomllib_import_error
    try:
        with open(args.config, "rb") as f:
            config = tomllib.load(f)
    except Exception as e:
        print(e)
        raise("Could not parse config toml file")

    if args.debug is not None:
        print("User config file: ")
        print(config)

    # Validate keys against known arguments
    valid_keys = {a.dest for a in parser._actions if a.dest != "help"}
    unknown = set(config) - valid_keys
    if unknown:
        parser.error(f"Unknown option(s) in config: {', '.join(sorted(unknown))}")

    # TOML values become defaults; CLI args override them
    parser.set_defaults(**config)

# parse all options
args = parser.parse_args()


if args.ph_low is None and args.ph_high is None:
    ph_low = args.ph
    ph_high = args.ph
elif args.ph_low is not None and args.ph_high is not None:
    ph_low = args.ph_low
    ph_high = args.ph_high
else:
    print("--ph_low and --ph_high work together, either use both or none.")
    sys.exit()

# openpyxl is needed by pandas to open excel xlsx files
def _exit_if_openpyxl_unavailable():
    try:
        import openpyxl
    except ImportError as e:
        if e.name == "openpyxl":
            print("\ninstall package openpyxl to open .xlsx files\n")
            print("available either from conda-forge:")
            print("  micromamba install -c conda-forge openpyxl")
            print("or alternatively from PyPI")
            print("  pip install openpyxl")
        else:
            raise e  # import error not from openpyxl, expose traceback
        sys.exit()
    return

extension = pathlib.Path(args.input).suffix
if extension == ".sdf":
    # as of rdkit 2025.09.3, removeHs=True in the MolFromMolBlock code path
    # adds explicit Hs, while Chem.RemoveHs does not. The explicit Hs
    # are incompatible with the tautomer reactions, so we keep Hs here
    # and call Chem.RemoveHs in the core object to avoid explicit Hs.
    supplier = Chem.SDMolSupplier(args.input, removeHs=False)
elif extension == ".mol":
    supplier = [Chem.MolFromMolFile(args.input, removeHs=False)]
elif extension == ".smi" or extension == ".smiles":
    supplier = SMIMolSupplierWrapper(args.input)
elif extension == ".cxsmiles":
    supplier = SMIMolSupplierWrapper(args.input, is_enamine_cxsmiles=True, titleLine=True)
elif extension == ".csv":
    supplier = read_spreadsheet(args.input, colNum=args.column)
elif extension == ".xlsx":
    _exit_if_openpyxl_unavailable()
    supplier = read_spreadsheet(args.input, colNum=args.column)
elif extension == ".cdxml" or extension == ".cdx":
    supplier = list(Chem.MolsFromCDXMLFile(args.input))
else:
    mol = Chem.MolFromSmiles(args.input)
    if mol is None:
        print("Input parsed as SMILES string, but conversion to RDKit mol failed.")
        print("The SMILES might be incorrect.")
        print("If you want to pass a filename, its extension must be .sdf/.mol/.smi/.smiles/.cxsmiles")
        sys.exit()
    supplier = [mol]

if args.template is not None:
    extension_template = pathlib.Path(args.template).suffix
    if extension_template == ".sdf":
        template_mol = next(Chem.SDMolSupplier(args.template, removeHs=False))
        template_mol = Chem.RemoveHs(template_mol)
    elif extension_template == ".mol":
        template_mol = Chem.MolFromMolFile(args.template, removeHs=False)
    else:
        print("You must provide a template with 3D coordinates in .sdf or .mol format")
        sys.exit()
else:
    template_mol = None

if args.template_smarts is not None:
    if args.template is None:
        print('If passing a template SMARTs you must provide a template molecule first.')
        sys.exit()
    if not isinstance(args.template_smarts, str):
        print("Template SMARTs must be a string")
    else:
        template_smarts = Chem.MolFromSmarts(args.template_smarts)
    if template_smarts is None:
        print('The provided SMARTs could not be converted into a molecule. Check your inputs.')
        sys.exit()
else:
    template_smarts = None

if args.wcg or args.name_from_prop or args.drop_duplicate_names:
    supplier = MolSupplier(
        supplier,
        name_from_prop=args.name_from_prop,
        rename_to_int=args.wcg,
        drop_duplicate_names=args.drop_duplicate_names,
    )

# output
do_gen2d = False # if output SDF and skip_gen3d, we will need 2D conformers
extension = pathlib.Path(args.out_fname).suffix
if extension == ".sdf":
    Writer = SDWriter
    if args.skip_gen3d:
        do_gen2d = True
elif extension == ".hdf5":
    if _got_h5py:
        Writer = HDF5Writer
    else:
        print(_h5py_import_error, file=sys.stderr)
        print("Could not import h5py. Install h5py to write .hdf5")
        sys.exit()
else:
    print("output file extension must be .sdf/.hdf5")
    sys.exit()


# if pka model is used, the default pka file must be used. 
if args.pka_model != "rules" and args.pka_fname != None:
    raise ValueError(f"pka_model = {args.pka_model} and --pka_fname are incompatible. Use default pka reaction rules.")

# read the model here to avoid reading in parallel
if args.pka_model != "rules":
    model_file = load_model()
else:
    model_file = None
 
if args.ff == "espaloma": 
    print("\n :warning: Note that espaloma may produce unphysical geometries if the starting structure is wrong\n")

scrub = Scrub(
    ph_low,
    ph_high,
    pka_fname=args.pka_fname,
    pka_model=args.pka_model,
    model_file=model_file,
    tauto_fname=args.tauto_fname,
    skip_acidbase=args.skip_acidbase,
    skip_tautomers=args.skip_tautomers,
    do_stereoisomers=args.do_stereoisomers,
    skip_ringfix=args.skip_ringfix,
    skip_gen3d=args.skip_gen3d,
    skip_amineflip=args.skip_amineflip,
    template=template_mol,
    template_smarts=template_smarts,
    do_gen2d=do_gen2d,
    max_ff_iter=args.max_ff_iter,
    skip_etkdg=args.skip_etkdg,
    num_internal_confs=args.num_internal_confs,
    min_output_confs=args.min_output_confs,
    etkdg_rng_seed=args.etkdg_rng_seed,
    use_random_coords=args.use_random_coords,
    ff=args.ff,
    ring_minimize=args.ring_minimize,
    energy_threshold=args.energy_threshold,
    keep_all_frags=args.keep_all_frags,
    charge_model=args.charge_model,
    debug=args.debug,
    num_etkdg_attempts=args.num_etkdg_attempts,
)

counter = {
    "supplied": 0,
    "rdkit_nope": 0,
    "ok_mols": 0,
    "isomers": 0,
    "conformers": 0,
    "failed": 0,
}


def write_and_log(isomer_list, log, counter, writer, failed_mol_writer=None):
    counter["supplied"] += 1
    if log["input_mol_none"]:
        counter["rdkit_nope"] += 1
    elif "exception" in log:
        counter["failed"] += 1
        input_mol = isomer_list
        if failed_mol_writer is not None:
            input_mol.SetProp("molscrub_caught_exception", str(log["exception"]))
            failed_mol_writer.write(input_mol)
        else:
            print(log["exception"], file=sys.stderr)
    elif type(isomer_list) == list and len(isomer_list):
        try:
            writer.write_mols(isomer_list, add_suffix=True, add_serial_suffix=args.wcg)
            counter["ok_mols"] += 1
        except Exception as e:
            print(e, file=sys.stderr)
            counter["failed"] += 1
            return
        counter["isomers"] += len(isomer_list)
        counter["conformers"] += sum([mol.GetNumConformers() for mol in isomer_list])
        if counter["supplied"] % 100 == 0:
            print("Scrub in progress. Here's how things are going:")
            print(get_info_str(counter))
    else:
        counter["failed"] += 1
        if "exception" in log:
            print(log["exception"], file=sys.stderr)
        print("Programming logic error. This should not be reached. Please report on GitHub")
        print("scrub_and_catch_errors returns (isomer_list_if_ok_else_input, log)")
        print("and it is expected that log (type dict) has key 'exception' if not returning a list")
        print("but that didn't happen.")


if args.write_failed_mols is not None:
     sdwriter_failures = Chem.SDWriter(args.write_failed_mols)
else:
     sdwriter_failures = None

def wrapper_scrub(input_mol):
    '''
    wrapper to the scrub function. This is needed for parallelism to work
    '''
    mols, log = scrub.scrub_and_catch_errors(input_mol)
    return mols, log

if __name__ == '__main__':
    with Writer(args.out_fname) as w:
        if args.cpu == 1:
            for input_mol in supplier:
                isomer_list, log = scrub.scrub_and_catch_errors(input_mol)
                write_and_log(isomer_list, log, counter, w, sdwriter_failures)
        else:
            if args.cpu < 1:
                nr_proc = multiprocessing.cpu_count()
            else:
                nr_proc = args.cpu
            
            p = multiprocessing.Pool(nr_proc - 1) # leave 1 for main process
            for (isomer_list, log) in p.imap_unordered(wrapper_scrub, supplier):
                write_and_log(isomer_list, log, counter, w, sdwriter_failures)
            p.close()
            p.join()

    if sdwriter_failures is not None:
        sdwriter_failures.close()

    print("Scrub completed.\nSummary of what happened:")
    print(get_info_str(counter), end="")

    if args.wcg:
        fname = pathlib.Path(args.out_fname).with_suffix(".renaming.json")
        print("Writing %s" % (fname))
        with open(fname, "w") as f:
            json.dump(supplier.counter_to_names, f)
        print("Done.")
