import ast
import dash
from dash import dcc, html, dash_table as dt
from dash.dependencies import Input, Output, State
import io
import json
from lmfit.model import load_modelresult
from lmfit.model import save_modelresult
import numpy as np
import os
import pandas as pd
import plotly
import urllib
from dash import dcc, html, dash_table as dt
from diffcapanalyzer.databasewrappers import if_file_exists_in_db
from diffcapanalyzer.databasewrappers import process_data, get_filename_pref, macc_chardis
from diffcapanalyzer.databasefuncs import init_master_table
from diffcapanalyzer.chachifuncs import col_variables
from diffcapanalyzer.databasefuncs import get_file_from_database
from diffcapanalyzer.chachifuncs import col_variables
from diffcapanalyzer.descriptors import generate_model


def parse_contents(
        decoded,
        filename,
        datatype,
        database,
        windowlength=9,
        polyorder=3):
    """Checks if the uploaded file exists in the database yet. Will
    process and add that file to the database if it doesn't appear in
    the master table yet. Otherwise will return html.Div that the
    file already exists in the database. """

    cleanset_name = get_filename_pref(filename) + 'CleanSet'
    # this gets rid of any filepath in the filename and just leaves the
    # clean set name as it appears in the database check to see if the
    # database exists, and if it does, check if the file exists.
    ans_p = if_file_exists_in_db(database, filename)
    if ans_p:
        df_clean = get_file_from_database(cleanset_name, database)
        new_peak_thresh = 0.7
        feedback = generate_model(
            df_clean, filename, new_peak_thresh, database)
        return 'That file exists in the database: ' + \
            str(get_filename_pref(filename))
    else:
        try:
            if datatype not in ['ARBIN', 'MACCOR']:
                print(f"[parse_contents] Invalid datatype: {datatype}")
                return f"Error: Invalid datatype '{datatype}'. Please select 'ARBIN' or 'MACCOR' before uploading."
            decoded_dataframe = decoded_to_dataframe(
                decoded, datatype, filename)
            process_data(
                filename,
                database,
                decoded_dataframe,
                datatype,
                windowlength,
                polyorder)
            df_clean = get_file_from_database(cleanset_name, database)
            new_peak_thresh = 0.7
            feedback = generate_model(
                df_clean, filename, new_peak_thresh, database)
            return 'New file has been processed: ' + \
                str(get_filename_pref(filename))
        except Exception as e:
            print(f"[parse_contents] File parsing error: {e}")
            import traceback
            traceback.print_exc()
            return 'There was a problem uploading that file. ' + \
                'Check the format of the upload file is as expected. Error: ' + str(e)


def decoded_to_dataframe(decoded, datatype, file_name):
    """Decodes the contents uploaded via the app. Returns
    contents as a dataframe. Accepts only csv files for
    both Arbin and MACCOR type data."""
    if decoded is None:
        try:
            data1 = pd.read_csv(file_name, index_col=False)
        except Exception as e:
            print(f"[decoded_to_dataframe] CSV read error (utf-8): {e}")
            try:
                data1 = pd.read_csv(file_name, delimiter='\t', index_col=False)
            except Exception as e2:
                print(f"[decoded_to_dataframe] CSV read error (tab): {e2}")
                raise
    else:
        try:
            contents = io.StringIO(decoded.decode('utf-8'))
        except Exception as e:
            print(f"[decoded_to_dataframe] UTF-8 decode error: {e}")
            try:
                contents = io.StringIO(decoded.decode('utf-16'))
            except Exception as e2:
                print(f"[decoded_to_dataframe] UTF-16 decode error: {e2}")
                raise
        try:
            data1 = pd.read_csv(contents, index_col=False)
        except Exception as e:
            print(f"[decoded_to_dataframe] CSV read error (utf-8): {e}")
            try:
                data1 = pd.read_csv(contents, delimiter='\t', index_col=False)
            except Exception as e2:
                print(f"[decoded_to_dataframe] CSV read error (tab): {e2}")
                raise
    if datatype == 'ARBIN':
        data1['datatype'] = 'ARBIN'
        expected_cols = [
            'Cycle_Index',
            'Voltage(V)',
            'Current(A)',
            'Charge_Capacity(Ah)',
            'Discharge_Capacity(Ah)',
            'Step_Index']
        assert all(item in list(data1.columns) for item in expected_cols)
    elif datatype == 'MACCOR':
        data1['MaccCharLab'] = data1.apply(
            lambda row: macc_chardis(row), axis=1)
        data1['Current(A)'] = data1['Current [A]'] * data1['MaccCharLab']
        data1['datatype'] = 'MACCOR'
        expected_cols = [
            'Cycle C',
            'Voltage [V]',
            'Current [A]',
            'Cap. [Ah]',
            'Md']
        assert all(item in list(data1.columns) for item in expected_cols)
        data1.rename(
            columns={
                'Cycle C': 'Cycle_Index',
                'Voltage [V]': 'Voltage(V)',
                'Current [A]': 'Abs_Current(A)',
                'Cap. [Ah]': 'Cap(Ah)'},
            inplace=True)
    else:
        None
    return data1


def pop_with_db(filename, database):
    """Returns dataframes that can be used to populate the app graphs.
    Finds the already existing file in the database and returns
    the cleaned version (as a dataframe) and the raw version
    (also as a dataframe)."""
    cleanset_name = get_filename_pref(filename) + 'CleanSet'
    rawset_name = get_filename_pref(filename) + 'Raw'
    if if_file_exists_in_db(database, filename):
        # then the file exists in the database and we can just read it
        df_clean = get_file_from_database(cleanset_name, database)
        df_raw = get_file_from_database(rawset_name, database)
        datatype = df_clean['datatype'].iloc[0]
        (cycle_ind_col, data_point_col, volt_col, curr_col, dis_cap_col,
         char_cap_col, charge_or_discharge) = col_variables(datatype)

    else:
        df_clean = None
        df_raw = None
        peakloc_dict = {}

    return df_clean, df_raw
