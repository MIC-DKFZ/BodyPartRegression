# SPDX-FileCopyrightText: Copyright 2025-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import shlex
import shutil
import sys
import tempfile

from bpreg.inference.inference_model import InferenceModel
from flame.star import StarAnalyzer, StarAggregator, StarModel
from input_crawler import InputCrawler, InputError, crawl_payload, load_case, save_local_mapping, write_nifti


class MyAnalyzer(StarAnalyzer):
    def __init__(self, flame, image_data, file_endings=None):
        """
        Initializes the Analyzer node.
        :param flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """

        super().__init__(flame)
        self.image_data = image_data
        self.file_endings = file_endings
        InputCrawler.from_file_endings(file_endings)  # stops the run here if an ending is not supported

        print("Init of analyzer finished ...")

    def analysis_method(self, data, aggregator_results):
        """
        Performs analysis on the retrieved data from data sources, including z-spacing validity checks and examined body part extraction.
        Only for CT images.

        :param data: List of dictionaries, each representing data from one data source.
                    - Each dictionary contains keys as query names and values as the data results.
                    - For example, values may be dicts (FHIR) or strings (S3 archive content).
        :param aggregator_results: Aggregated results from previous iterations.
                                - None for the first iteration.
                                - Contains output from the aggregator’s aggregation_method in later iterations.
        :return: Dictionary containing the results of the analysis for each image node,
                e.g., patient counts, error messages, or check results.
        """

        try:
            crawl = crawl_payload(data, keys=[self.image_data] if self.image_data else None, file_endings=self.file_endings)
        except InputError as error:  # messages without paths
            return {"summary": {"error": str(error)}, "node_id": self.flame.get_id()}
        except Exception as error:
            return {"summary": {"error": f"Input could not be read ({type(error).__name__})."}, "node_id": self.flame.get_id()}

        converted = tempfile.mkdtemp()
        try:
            save_local_mapping(self.flame, crawl.local_mapping())
            print(f"Found {crawl.summary()}")

            model_inference = InferenceModel("/src/models/public_bpr_model/", warning_to_error=True, gpu=False)

            result_dict = {case_id: {"basic_error": reason} for case_id, reason in crawl.invalid_reasons().items()}
            for case in crawl.cases:
                if case.modality not in (None, "CT"):
                    result_dict[case.case_id] = {"basic_error": f"Modality {case.modality} is not supported, only CT."}
                    continue
                try:
                    loaded = load_case(case)
                except Exception as error:
                    # no str(error): SimpleITK/MITK messages can contain paths
                    result_dict[case.case_id] = {"basic_error": f"Image could not be processed ({type(error).__name__})."}
                    continue
                for img_id, reason in loaded.problems.items():
                    result_dict[img_id] = {"basic_error": reason}

                for volume in loaded.volumes:
                    img_id = volume.volume_id
                    print(f"Processing {img_id}")
                    try:
                        nifti_path = write_nifti(volume, os.path.join(converted, f"{img_id}.nii.gz"))
                        result_dict[img_id] = {"json": model_inference.nifti2json(nifti_path=str(nifti_path))}
                    except Exception as e:
                        result_dict[img_id] = {"basic_error": "Body part regression failed."}
                        print(f"notification: skipping case {img_id}: {type(e).__name__}")

            result_dict["summary"] = crawl.summary()  # counts only, no IDs or paths
            result_dict["node_id"] = self.flame.get_id()  # the result list is not ordered by node
            print("Processing done.")
            return result_dict
        finally:
            crawl.cleanup()
            shutil.rmtree(converted, ignore_errors=True)


class MyAggregator(StarAggregator):
    def __init__(self, flame):
        """
        Initializes the custom Aggregator node.

        :param flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """
        super().__init__(flame)

        print("Init of aggregator finished ...")


    def aggregation_method(self, analysis_results):
        """
        Aggregates the analysis results from multiple analyzers into one dictionary.

        :return: analysis_results (dict): A single dictionary combining all individual results.
        """
        return analysis_results
    

    def has_converged(self, result, last_result, num_iterations=None):
        """
        Checks whether the analysis has converged if 'simple_analysis' in 'StarModel' is set to False.
        Always returns True, since only one iteration round is performed.  

        :return (bool): True, indicating convergence after a single round.
        """
        return True 


def main():
    """
    Entry point to initialize and run the StarModel pipeline.
    Parses console arguments and passes them to MyAnalyzer.
    """
    parser = argparse.ArgumentParser(description="Run StarModel pipeline with custom analyzer parameters.")
    parser.add_argument("--image_data", type=str, default=None, help="S3 key of the input images (default: all files)")
    parser.add_argument("--file_endings", nargs="+", default=None, help="List of file endings to include (default: .dcm)")
    parser.add_argument("--query_keys", nargs="*", default=None, help="Optional S3 keys for StarModel query")

    argv = sys.argv[1:]
    if len(argv) == 1 and " " in argv[0]:
        argv = shlex.split(argv[0])

    args, unknown = parser.parse_known_args(argv)
    analyzer_kwargs = {'image_data':args.image_data,
                       'file_endings': args.file_endings}
    
    query = args.query_keys if args.query_keys is not None else [args.image_data] if args.image_data else None

    StarModel(
        analyzer=MyAnalyzer,
        aggregator=MyAggregator,
        data_type='s3',
        query=query,
        simple_analysis=True,
        output_type='pickle',
        analyzer_kwargs=analyzer_kwargs
    )


if __name__ == "__main__":
    main()




