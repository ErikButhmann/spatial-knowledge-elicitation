from pathlib import Path
import pandas as pd
import geopandas as geopd

# import main functions
from src.main import elicitate_spatial_relationship_knowledge, evaluate_binary_classification, evaluate_graph_comparison_promptvprompt, evaluate_graph_comparison_LLMvLLM, evaluate_consistency

# import triple support
from src.triple_structure.triple import Triple
from src.triple_structure.triple_container_generator import TripleListDfGenerator, TripleListSetGenerator
from src.triple_structure.triple_list import TripleList

# import Prompt Types
from src.prompts.bool_prompt import BoolPrompt
from src.prompts.cloze_prompt import ClozePrompt
from src.prompts.triple_creation_prompt import TripleCreationPrompt

# import evaluation measures
from src.evaluation.binary_classification import Accuracy, FalseNegativeRate, FalsePositiveRate, Precision, Recall, TrueNegativeRate, F1
from src.evaluation.constraint_consistency import ConditionalViolation
from src.evaluation.graph_similarity import DeltaCon, Euclidean, Jaccard



# path organization
PROJECT_ROOT = Path().resolve()
DATA_DIR = PROJECT_ROOT / 'data'


#####################################################################################
# to use this script you must make sure that the OUTPUT FOLDERS specified in the elicitation and evaluation function at the end of this script EXIST. If they do not exist the script will fail. You can specify your own folders in the functions' parameters if you wish.
# in addition you must make sure that the DATA that is linked in the Readme.md in the data directory IS AVAILABLE in the data directory
# this script creates the ground truth and elicits models of geospatial knowledge from the LLMs for the river case study
# first the ground truth data is prepared using GeoPandas and manually
# after this the functions from the main module are used to elicit and to evaluate models of geospatial knowledge
#####################################################################################

### Preparing ground truth data ####

### federal states
# loading federal states
federal_states = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_lan')
# select needed columns, filter for rows which represent actual federal states and not special areas
# GEN = GeografischerName; SDV_ARS = code of administrative center; ARS = code of region
federal_states = federal_states.loc[(federal_states['GF'] == 9) & (federal_states['BSG'] == 1), ['GEN', 'SDV_ARS', 'ARS', 'geometry']]


### cities
# loading municipalities
municipalities = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_gem')

## capitals
# filter municipalities for capitals using code of its administrative center
capitals = municipalities.loc[municipalities['ARS'].isin(federal_states.loc[:,'SDV_ARS']), ['GEN', 'ARS', 'geometry']]
# filter out city states (same names as federal states)
capitals = capitals.loc[~capitals['GEN'].isin(federal_states.loc[:,'GEN']), :]

## big cities
# loading population count from federal statistic
pop_count = pd.read_excel(DATA_DIR / 'pop_31122023_Auszug_GV.xlsx', sheet_name='Onlineprodukt_Gemeinden31122023', usecols='A:H, J', skiprows=6, skipfooter=12, header = None,
                          names=['Satzart', 'Textkennzeichen', 'Land', 'RB', 'Kreis', 'VB', 'Gem', 'Gemeindename', 'pop_total'],
                          dtype={'Satzart':str, 'Textkennzeichen':str, 'Land':str, 'RB':str, 'Kreis':str, 'VB':str, 'Gem':str, 'Gemeindename':str, 'pop_total':'Int64'})
# adding municipality code column to population count data
pop_count['ARS'] = pop_count['Land'] + pop_count['RB'] + pop_count['Kreis'] + pop_count['VB'] + pop_count['Gem']
# filter out capital municipalities and city states
big_cities = municipalities.loc[(~municipalities['GEN'].isin(capitals.loc[:,'GEN'])) & (~municipalities['GEN'].isin(federal_states.loc[:,'GEN'])), ['GEN', 'ARS', 'geometry']]
# joining population count to cities
big_cities = pd.merge(big_cities, pop_count, how="left", on="ARS").loc[:, ['GEN', 'ARS', 'geometry', 'pop_total']] # type: ignore
# sorting cities by population
big_cities.sort_values(by='pop_total', ascending=False, inplace=True)
big_cities_top10 = big_cities.iloc[:10, :]


### Germany
# loading Germany 
germ = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_sta')
# select needed columns, filter for rows which represent actual land borders and not special areas
# GEN = GeografischerName; ARS = code of region
germ = germ.loc[germ['OBJID'] == 'DEBKGVGB00000CF0', ['GEN', 'ARS', 'geometry']]


### all administrative entities
all_entities = pd.concat([germ, federal_states.drop('SDV_ARS', axis='columns'), big_cities_top10.drop('pop_total', axis='columns'), capitals], ignore_index=True)


### translations
# dictionary with translations German -> English
GERMAN_TO_ENGLISH = {
    'Deutschland': 'Germany',
    'Schleswig-Holstein': 'Schleswig-Holstein',
    'Hamburg': 'Hamburg',
    'Niedersachsen': 'Lower Saxony',
    'Bremen': 'Bremen',
    'Nordrhein-Westfalen': 'North Rhine-Westphalia',
    'Hessen': 'Hesse',
    'Rheinland-Pfalz': 'Rhineland-Palatinate',
    'Baden-Württemberg': 'Baden-Württemberg',
    'Bayern': 'Bavaria',
    'Saarland': 'Saarland',
    'Berlin': 'Berlin',
    'Brandenburg': 'Brandenburg',
    'Mecklenburg-Vorpommern': 'Mecklenburg-Western Pomerania',
    'Sachsen': 'Saxony',
    'Sachsen-Anhalt': 'Saxony-Anhalt',
    'Thüringen': 'Thuringia',
    'Köln': 'Cologne',
    'Frankfurt am Main': 'Frankfurt',
    'Leipzig': 'Leipzig',
    'Dortmund': 'Dortmund',
    'Essen': 'Essen',
    'Nürnberg': 'Nuremberg',
    'Duisburg': 'Duisburg',
    'Bochum': 'Bochum',
    'Wuppertal': 'Wuppertal',
    'Bielefeld': 'Bielefeld',
    'Kiel': 'Kiel',
    'Hannover': 'Hanover',
    'Düsseldorf': 'Düsseldorf',
    'Wiesbaden': 'Wiesbaden',
    'Mainz': 'Mainz',
    'Stuttgart': 'Stuttgart',
    'München': 'Munich',
    'Saarbrücken': 'Saarbrücken',
    'Potsdam': 'Potsdam',
    'Schwerin': 'Schwerin',
    'Dresden': 'Dresden',
    'Magdeburg': 'Magdeburg',
    'Erfurt': 'Erfurt'
}
# apply translations to dataframe
# adds a new column which English names
all_entities['GEN_EN'] = all_entities['GEN'].apply(lambda german_name: GERMAN_TO_ENGLISH.get(german_name, german_name))



### Elbe
# create Elbe relations by hand
# relations between involved administrative entities are computed automatically
elbe_triple_list = TripleList[Triple](triples=[
        Triple(subject='Elbe', predicate='crosses', object='Germany'),
        Triple(subject='Elbe', predicate='crosses', object='Dresden'),
        Triple(subject='Elbe', predicate='crosses', object='Saxony'),
        Triple(subject='Elbe', predicate='crosses', object='Saxony-Anhalt'),
        Triple(subject='Elbe', predicate='crosses', object='Lower Saxony'),
        Triple(subject='Elbe', predicate='crosses', object='Hamburg'),
        Triple(subject='Elbe', predicate='crosses', object='Magdeburg'),
        Triple(subject='Elbe', predicate='touches', object='Mecklenburg-Western Pomerania'),
        Triple(subject='Elbe', predicate='touches', object='Brandenburg'),
        Triple(subject='Elbe', predicate='touches', object='Schleswig-Holstein'),
        Triple(subject='Elbe', predicate='disjoint', object='Potsdam'),
        Triple(subject='Elbe', predicate='disjoint', object='Schwerin'),
        Triple(subject='Elbe', predicate='disjoint', object='Hannover'),
        Triple(subject='Elbe', predicate='disjoint', object='Kiel'),

        Triple(subject='Germany', predicate='crosses', object='Elbe'),
        Triple(subject='Dresden', predicate='crosses', object='Elbe'),
        Triple(subject='Saxony', predicate='crosses', object='Elbe'),
        Triple(subject='Saxony-Anhalt', predicate='crosses', object='Elbe'),
        Triple(subject='Lower Saxony', predicate='crosses', object='Elbe'),
        Triple(subject='Hamburg', predicate='crosses', object='Elbe'),
        Triple(subject='Magdeburg', predicate='crosses', object='Elbe'),
        Triple(subject='Mecklenburg-Western Pomerania', predicate='touches', object='Elbe'),
        Triple(subject='Brandenburg', predicate='touches', object='Elbe'),
        Triple(subject='Schleswig-Holstein', predicate='touches', object='Elbe'),
        Triple(subject='Potsdam', predicate='disjoint', object='Elbe'),
        Triple(subject='Schwerin', predicate='disjoint', object='Elbe'),
        Triple(subject='Hannover', predicate='disjoint', object='Elbe'),
        Triple(subject='Kiel', predicate='disjoint', object='Elbe')
    ]
)


# ## Rhine
# # create Rhine relations by hand
# rhine_triple_list = TripleList[Triple](triples=[
#         Triple(subject='Rhine', predicate='crosses', object='Germany'),
#         Triple(subject='Rhine', predicate='crosses', object='Duisburg'),
#         Triple(subject='Rhine', predicate='crosses', object='Düsseldorf'),
#         Triple(subject='Rhine', predicate='crosses', object='Cologne'),
#         Triple(subject='Rhine', predicate='crosses', object='North Rhine-Westphalia'),
#         Triple(subject='Rhine', predicate='crosses', object='Rhineland-Palatinate'),
#         Triple(subject='Rhine', predicate='touches', object='Baden-Württemberg'),
#         Triple(subject='Rhine', predicate='touches', object='Hesse'),
#         Triple(subject='Rhine', predicate='touches', object='Mainz'),
#         Triple(subject='Rhine', predicate='touches', object='Wiesbaden'),

#         Triple(subject='Germany', predicate='crosses', object='Rhine'),
#         Triple(subject='Duisburg', predicate='crosses', object='Rhine'),
#         Triple(subject='Düsseldorf', predicate='crosses', object='Rhine'),
#         Triple(subject='Cologne', predicate='crosses', object='Rhine'),
#         Triple(subject='North Rhine-Westphalia', predicate='crosses', object='Rhine'),
#         Triple(subject='Rhineland-Palatinate', predicate='crosses', object='Rhine'),
#         Triple(subject='Baden-Württemberg', predicate='touches', object='Rhine'),
#         Triple(subject='Hesse', predicate='touches', object='Rhine'),
#         Triple(subject='Mainz', predicate='touches', object='Rhine'),
#         Triple(subject='Wiesbaden', predicate='touches', object='Rhine')
#     ]
# )


### elbe admin entities
# select admin entities from all_entities
elbe_admin_entities = all_entities[all_entities['GEN_EN'].isin(['Germany','Brandenburg', 'Mecklenburg-Western Pomerania', 'Saxony', 'Saxony-Anhalt', 'Dresden', 'Magdeburg', 'Schleswig-Holstein', 'Hamburg', 'Lower Saxony', 'Potsdam', 'Schwerin', 'Hannover', 'Kiel']) ]

# get relations between admin entities using dataframe triple list generator
generator_df = TripleListDfGenerator(name_col='GEN_EN')
elbe_admin_ground_truth = generator_df.create_triple_container(elbe_admin_entities, relationships=[geopd.GeoSeries.crosses, geopd.GeoSeries.touches, geopd.GeoSeries.disjoint])

# combining triples from hand-crafted triple-lists and admin-triple-list
generator_set = TripleListSetGenerator()
elbe_ground_truth = generator_set.create_triple_container((elbe_admin_ground_truth.get_model_triples().union(elbe_triple_list.get_model_triples())), relationships=[])

# for rel in sorted(elbe_ground_truth.get_model_predicates()):
#     print('===========\n' + rel)
#     rela_list = []
#     for triple in elbe_ground_truth.get_model_triples_by_predicate()[rel]:
#         rela_list.append(triple.get_subject() + ', ' + triple.get_predicate() + ', ' + triple.get_object())
#     rela_list.sort()
#     for trip in rela_list:
#         print(trip)

# my_bool_prompt_south = BoolPrompt(elbe_ground_truth)
# user_prompt = my_bool_prompt_south.get_user_content()
# print('Elbe: ' + str(len(user_prompt)))

# ### rhine and elbe admin entities
# # select admin entities from all_entities
# rhine_elbe_admin_entities = all_entities[all_entities['GEN_EN'].isin(['Germany','Brandenburg', 'Mecklenburg-Western Pomerania', 'Saxony', 'Saxony-Anhalt', 'Dresden', 'Magdeburg', 'Schleswig-Holstein', 'Hamburg', 'Lower Saxony', 'Duisburg', 'Düsseldorf', 'Cologne', 'North Rhine-Westphalia', 'Rhineland-Palatinate', 'Baden-Württemberg', 'Hesse', 'Mainz', 'Wiesbaden']) ]

# # get relations between admin entities using dataframe triple list generator
# generator_df = TripleListDfGenerator(name_col='GEN_EN')
# rhine_elbe_admin_ground_truth = generator_df.create_triple_container(rhine_elbe_admin_entities, relationships=[geopd.GeoSeries.crosses, geopd.GeoSeries.touches])

# # combining triples from hand-crafted triple-lists and admin-triple-list
# generator_set = TripleListSetGenerator()
# rhine_elbe_ground_truth = generator_set.create_triple_container((rhine_elbe_admin_ground_truth.get_model_triples().union(rhine_triple_list.get_model_triples()).union(elbe_triple_list.get_model_triples())), relationships=[])



#####################################################################################
#### elicitation and evaluation ####

# eliciting knowledge from LLMs
# qwen3-235b-a22b produces timeout errors because it takes too long to answer cloze-prompts (and presumably BoolPrompts)
# Therefore, we remove qwen3-235b-a22b here from the list of LLMs
elicitate_spatial_relationship_knowledge(ground_truth=elbe_ground_truth,
                                         prompts=[BoolPrompt, ClozePrompt, TripleCreationPrompt],
                                         llms= ['qwen3-235b-a22b', 'deepseek-r1', 'gemma-3-27b-it', 'gemini-2.5-flash', 'gpt-5-mini', 'claude-sonnet-4'],
                                         runs=5,
                                         save_folder=str(DATA_DIR / 'results_3' / 'river'))


# evaluation with binary classification
evaluate_binary_classification(result_folder=str(DATA_DIR / 'results_3' / 'river'),
                                            eval_techniques=[Accuracy, Precision, Recall, TrueNegativeRate, FalsePositiveRate, FalseNegativeRate, F1])


# evaluation with graph comparison prompt vs. prompt
# the following three functions produce results that were not part of the original thesis but were implemented anyways
evaluate_graph_comparison_promptvprompt(result_folder=str(DATA_DIR / 'results_3' / 'river'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])


# evaluation with graph comparison LLM vs. LLM
evaluate_graph_comparison_LLMvLLM(result_folder=str(DATA_DIR / 'results_3' / 'river'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])


# evaluation with consistency
evaluate_consistency(result_folder=str(DATA_DIR / 'results_3' / 'river'),
                                                    eval_techniques=[ConditionalViolation])
