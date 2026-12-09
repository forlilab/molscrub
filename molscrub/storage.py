import multiprocessing

from rdkit import Chem
import pandas as pd
import pathlib

from rdkit.Chem import rdMolInterchange
import json
from contextlib import suppress

with suppress(ImportError):
    # no need to checks, this is already checked in scrub.py
    import h5py 

def read_spreadsheet(filename: str,
        sanitize: bool = True,
        dropNone = True,
        colNum: int = 0):
    """
    Read CSV or XLSX files with SMILES
    and return list of mols.
    """
    extension = pathlib.Path(filename).suffix

    if extension == ".csv":
        smiles_pd = pd.read_csv(filename, 
                                usecols=[colNum], 
                                skip_blank_lines=True, 
                                names=["smiles"], 
                                header=0)
    elif extension == ".xlsx":
        smiles_pd = pd.read_excel(filename, usecols=[colNum], names=["smiles"], header=0)
        smiles_pd = smiles_pd.dropna(how="all")

    mol_list = smiles_pd["smiles"].apply(lambda x: Chem.MolFromSmiles(x, sanitize=sanitize))

    if dropNone:
        mol_list = mol_list.dropna()

    return mol_list.to_list()


class SMIMolSupplierWrapper:
    """RDKit SMI molecule supplier wrapper."""

    def __init__(
        self,
        filename: str,
        sanitize: bool = True,
        titleLine: bool = False,
        queue_err: multiprocessing.Queue = None,
        discarded_input_fname: str = None,
        is_enamine_cxsmiles: bool = False,
        _stop_at_defaults: bool = False,
    ):
        self.filename = filename
        self.sanitize = sanitize
        self.titleLine = titleLine
        self.queue_err = queue_err
        self.discarded_input_fname = discarded_input_fname
        self.is_enamine_cxsmiles = is_enamine_cxsmiles
        if _stop_at_defaults:
            return
        self.fp_input = open(filename, "r")
        self.fp_errors = None
        self._buff = []
        if self.titleLine:
            self.fp_input.readline() # ditch first line
        # print("INITIALIZED", self.titleLine)
        # print("INITIALIZED", self.queue_err)

    def _close_fp(self):
        """close all potential file pointers"""
        self.fp_input.close()
        if not self.fp_errors is None:
            self.fp_errors.close()

    def __iter__(self):
        self.fp_input.seek(0)
        if self.titleLine:
            self.fp_input.readline() # ditch first line
        return self

    def reset(self): # same interface as rdkit.Chem.SDMolSupplier
        self.fp_input.seek(0)
        if self.titleLine:
            self.fp_input.readline() # ditch first line

    def __next__(self):
        """iterator step"""
        while True:
            line = self.fp_input.readline()
            # readline() returns "" at the end of file, "\n" for empty lines in the file
            if not line:
                self.fp_input.close()
                if not self.fp_errors is None:
                    self.fp_errors.close()
                raise StopIteration
            # skip empty lines
            if not line.strip():
                continue
            try:
                if self.is_enamine_cxsmiles:
                    smiles, name, _ = line.split("\t", maxsplit=2)
                    mol = Chem.MolFromSmiles(smiles, sanitize=self.sanitize)
                    mol.SetProp("_Name", name) 
                else:
                    mol = Chem.MolFromSmiles(line, sanitize=self.sanitize)
                if mol is None:
                    if not self.queue_err is None:
                        self.queue_err.put(("input", line), block=True)
                    if not self.discarded_input_fname is None:
                        if self.fp_errors is None:
                            self.fp_errors = open(self.discarded_input_fname)
                        self.fp_errors.write(line + "\n")
                return mol
            except:
                if not self.queue_err is None:
                    self.queue_err.put(("input", line), block=True)
                if not self.discarded_input_fname is None:
                    if self.fp_errors is None:
                        self.fp_errors = open(self.discarded_input_fname)
                    self.fp_errors.write(line + "\n")
                return None

class MolSupplier:
    """wraps other suppliers (e.g. Chem.SDMolSupplier) to change non-integer
        molecule names to integers, and to set rdkit mol names from properties
    """

    def __init__(self, supplier, 
                 name_from_prop=None, 
                 rename_to_int=False, 
                 nr_digits=10, 
                 drop_duplicate_names=False):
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

    def __getitem__(self, idx):
        """random access through the wrapped supplier; only name_from_prop is
            applied, as rename_to_int and drop_duplicate_names depend on iteration"""
        mol = self.supplier[idx]
        if mol is not None and self.name_from_prop:
            mol.SetProp("_Name", mol.GetProp(self.name_from_prop))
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



class SDWriter:
    """support Python's `with` statement and always write all conformers"""

    def __init__(self, filename, additional_props):
        self.filename = filename
        self.additional_props = additional_props # dictionary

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

    def __init__(self, filename, additional_props):
        self.filename = filename
        self.additional_props = additional_props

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
        nr_isomers = len(mol_group)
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
            index = self.mols.shape[0]
            self.mols.resize((index + 1, ))
            self.mols[index] = rdMolInterchange.MolToJSON(mol)
            self.group_id.resize((index + 1, ))
            self.group_id[index] = self.counter_mol_group
        self.counter_mol_group += 1

