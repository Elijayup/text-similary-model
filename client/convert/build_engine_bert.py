#
# SPDX-FileCopyrightText: Copyright (c) 1993-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
import sys
import logging
import argparse
# import inferx

import numpy as np
import tensorrt as trt
import pycuda.autoinit
import pycuda.driver as cuda

logging.basicConfig(level=logging.INFO)
logging.getLogger("EngineBuilder").setLevel(logging.INFO)
log = logging.getLogger("EngineBuilder")

def get_shape(s):
    result = {}
    shape_list = s.strip().split(',')
    for item in shape_list:
        input_name, shape = item.split(':')
        result[input_name] = [int(v) for v in shape.split('x')]
    return result


import random

import numpy as np
from PIL import Image


class ImageBatcher:
    """
    Creates batches of pre-processed images.
    """

    def __init__(self, input, shapes, dtypes, max_num_images=None, exact_batches=False, preprocessor="EfficientDet", shuffle_files=False):
        """
        :param input: The input directory to read images from.
        :param shape: The tensor shape of the batch to prepare, either in NCHW or NHWC format.
        :param dtype: The (numpy) datatype to cast the batched data to.
        :param max_num_images: The maximum number of images to read from the directory.
        :param exact_batches: This defines how to handle a number of images that is not an exact multiple of the batch
        size. If false, it will pad the final batch with zeros to reach the batch size. If true, it will *remove* the
        last few images in excess of a batch size multiple, to guarantee batches are exact (useful for calibration).
        :param preprocessor: Set the preprocessor to use, depending on which network is being used.
        :param shuffle_files: Shuffle the list of files before batching.
        """
        # Find images in the given input path
        input = os.path.realpath(input)
        self.images = []

        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".pt"]

        def is_image(path):
            return os.path.isfile(path) and os.path.splitext(path)[1].lower() in extensions

        if os.path.isdir(input):
            self.images = [os.path.join(input, f) for f in os.listdir(input) if is_image(os.path.join(input, f))]
            self.images.sort()
            if shuffle_files:
                random.seed(47)
                random.shuffle(self.images)
        elif os.path.isfile(input):
            if is_image(input):
                self.images.append(input) 
        self.num_images = len(self.images)
        if self.num_images < 1:
            print("No valid {} images found in {}".format("/".join(extensions), input))
            sys.exit(1)

        # Handle Tensor Shape
        self.dtypes = dtypes
        self.shapes = shapes

        self.batch_size = shapes[0][0]
        assert self.batch_size > 0
        self.format = "NCW"
        self.len = self.shapes[0][2]

        # Adapt the number of images as needed
        if max_num_images and 0 < max_num_images < len(self.images):
            self.num_images = max_num_images
        if exact_batches:
            self.num_images = self.batch_size * (self.num_images // self.batch_size)
        if self.num_images < 1:
            print("Not enough images to create batches")
            sys.exit(1)
        self.images = self.images[0 : self.num_images]

        # Subdivide the list of images into batches
        self.num_batches = 1 + int((self.num_images - 1) / self.batch_size)
        self.batches = []
        for i in range(self.num_batches):
            start = i * self.batch_size
            end = min(start + self.batch_size, self.num_images)
            self.batches.append(self.images[start:end])

        # Indices
        self.image_index = 0
        self.batch_index = 0

        self.preprocessor = preprocessor

    def preprocess_image(self, image_path):
        """
        The image preprocessor loads an image from disk and prepares it as needed for batching. This includes padding,
        resizing, normalization, data type casting, and transposing.
        This Image Batcher implements one algorithm for now:
        * EfficientDet: Resizes and pads the image to fit the input size.
        :param image_path: The path to the image on disk to load.
        :return: Two values: A numpy array holding the image sample, ready to be contacatenated into the rest of the
        batch, and the resize scale used, if any.
        """

        def resize_pad(image, pad_color=(0, 0, 0)):
            """
            A subroutine to implement padding and resizing. This will resize the image to fit fully within the input
            size, and pads the remaining bottom-right portions with the value provided.
            :param image: The PIL image object
            :pad_color: The RGB values to use for the padded area. Default: Black/Zeros.
            :return: Two values: The PIL image object already padded and cropped, and the resize scale used.
            """
            width, height = image.size
            width_scale = width / self.width
            height_scale = height / self.height
            scale = 1.0 / max(width_scale, height_scale)
            image = image.resize((round(width * scale), round(height * scale)), resample=Image.BILINEAR)
            pad = Image.new("RGB", (self.width, self.height))
            pad.paste(pad_color, [0, 0, self.width, self.height])
            pad.paste(image)
            return pad, scale

        image_path_1 = image_path.replace('.pt', '-input_conv.npy')
        image_path_2 = image_path.replace('.pt', '-cond_up1.npy')
        np_input_conv = np.load(image_path_1, allow_pickle=True)
        np_cond_up1 = np.load(image_path_2, allow_pickle=True)

        # scale = None
        # image = Image.open(image_path)
        # image = image.convert(mode="RGB")
        # if self.preprocessor == "EfficientDet":
        #     # For EfficientNet V2: Resize & Pad with ImageNet mean values and keep as [0,255] Normalization
        #     image, scale = resize_pad(image, (124, 116, 104))
        #     image = np.asarray(image, dtype=self.dtype)
        #     # [0-1] Normalization, Mean subtraction and Std Dev scaling are part of the EfficientDet graph, so
        #     # no need to do it during preprocessing here
        # else:
        #     print("Preprocessing method {} not supported".format(self.preprocessor))
        #     sys.exit(1)
        # if self.format == "NCHW":
        #     image = np.transpose(image, (2, 0, 1))
        # print(np_input_conv, np_cond_up1)
        # print(np_input_conv.shape, np_cond_up1.shape)
        return np_input_conv, np_cond_up1

    def get_batch(self):
        """
        Retrieve the batches. This is a generator object, so you can use it within a loop as:
        for batch, images in batcher.get_batch():
           ...
        Or outside of a batch with the next() function.
        :return: A generator yielding three items per iteration: a numpy array holding a batch of images, the list of
        paths to the images loaded within this batch, and the list of resize scales for each image in the batch.
        """
        for i, batch_images in enumerate(self.batches):
            batch_datas = []
            for shape, dtype in zip(self.shapes, self.dtypes):
                batch_data = np.zeros(shape, dtype=dtype)
                print(batch_data.shape)
                batch_datas.append(batch_data)
            for i, image in enumerate(batch_images):
                self.image_index += 1
                single_input_datas = self.preprocess_image(image)
                for batch_data, single_input_data in zip(batch_datas, single_input_datas):
                    batch_data[i] = single_input_data
            self.batch_index += 1
            yield batch_datas


class EngineCalibrator(trt.IInt8EntropyCalibrator2):
    """
    Implements the INT8 Entropy Calibrator 2.
    """

    def __init__(self, cache_file):
        """
        :param cache_file: The location of the cache file.
        """
        super().__init__()
        self.cache_file = cache_file
        self.image_batcher = None
        self.batch_allocation = None
        self.batch_generator = None

    def set_image_batcher(self, image_batcher: ImageBatcher):
        """
        Define the image batcher to use, if any. If using only the cache file, an image batcher doesn't need
        to be defined.
        :param image_batcher: The ImageBatcher object
        """
        self.image_batcher = image_batcher
        sizes = [int(np.dtype(dtype).itemsize * np.prod(shape)) for dtype, shape in zip(self.image_batcher.dtypes, self.image_batcher.shapes)]
        self.batch_allocations = [cuda.mem_alloc(size) for size in sizes]
        self.batch_generator = self.image_batcher.get_batch()

    def get_batch_size(self):
        """
        Overrides from trt.IInt8EntropyCalibrator2.
        Get the batch size to use for calibration.
        :return: Batch size.
        """
        if self.image_batcher:
            return self.image_batcher.batch_size
        return 1

    def get_batch(self, names):
        """
        Overrides from trt.IInt8EntropyCalibrator2.
        Get the next batch to use for calibration, as a list of device memory pointers.
        :param names: The names of the inputs, if useful to define the order of inputs.
        :return: A list of int-casted memory pointers.
        """
        if not self.image_batcher:
            return None
        try:
            batch_inputs = next(self.batch_generator)
            log.info("Calibrating image {} / {}".format(self.image_batcher.image_index, self.image_batcher.num_images))
            assert len(batch_inputs) == len(self.batch_allocations)
            result = []
            for batch_allocation, batch_input in zip(self.batch_allocations, batch_inputs):
                cuda.memcpy_htod(batch_allocation, np.ascontiguousarray(batch_input))
                result.append(int(batch_allocation))
            return result
        except StopIteration:
            log.info("Finished calibration batches")
            return None

    def read_calibration_cache(self):
        """
        Overrides from trt.IInt8EntropyCalibrator2.
        Read the calibration cache file stored on disk, if it exists.
        :return: The contents of the cache file, if any.
        """
        if self.cache_file is not None and os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                log.info("Using calibration cache file: {}".format(self.cache_file))
                return f.read()

    def write_calibration_cache(self, cache):
        """
        Overrides from trt.IInt8EntropyCalibrator2.
        Store the calibration cache to a file on disk.
        :param cache: The contents of the calibration cache to store.
        """
        if self.cache_file is None:
            return
        with open(self.cache_file, "wb") as f:
            log.info("Writing calibration cache data to: {}".format(self.cache_file))
            f.write(cache)


class EngineBuilder:
    """
    Parses an ONNX graph and builds a TensorRT engine from it.
    """

    def __init__(self, verbose=False, workspace=8):
        """
        :param verbose: If enabled, a higher verbosity level will be set on the TensorRT logger.
        :param workspace: Max memory workspace to allow, in Gb.
        """
        self.trt_logger = trt.Logger(trt.Logger.INFO)
        if verbose:
            self.trt_logger.min_severity = trt.Logger.Severity.VERBOSE

        trt.init_libnvinfer_plugins(self.trt_logger, namespace="")

        self.builder = trt.Builder(self.trt_logger)
        self.config = self.builder.create_builder_config()
        self.config.max_workspace_size = workspace * (2 ** 30)
        self.config.set_tactic_sources(
                    tactic_sources=1 << int(trt.TacticSource.CUBLAS)
                    | 1 << int(trt.TacticSource.CUBLAS_LT)
                    | 1 << int(trt.TacticSource.CUDNN)  # trt advised to use cuDNN for transfo architecture
        )

        self.network = None
        self.parser = None
        log.info("EngineBuilder init finished.")

    def create_network(self, onnx_path, batch_size, dynamic_batch_size=None, minShapes=None, optShapes=None, maxShapes=None):
        """
        Parse the ONNX graph and create the corresponding TensorRT network definition.
        :param onnx_path: The path to the ONNX graph to load.
        :param batch_size: Static batch size to build the engine with.
        :param dynamic_batch_size: Dynamic batch size to build the engine with, if given,
        batch_size is ignored, pass as a comma-separated string or int list as MIN,OPT,MAX
        """
        network_flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

        self.network = self.builder.create_network(network_flags)
        self.parser = trt.OnnxParser(self.network, self.trt_logger)

        onnx_path = os.path.realpath(onnx_path)
        with open(onnx_path, "rb") as f:
            if not self.parser.parse(f.read()):
                log.error("Failed to load ONNX file: {}".format(onnx_path))
                for error in range(self.parser.num_errors):
                    log.error(self.parser.get_error(error))
                sys.exit(1)

        log.info("Network Description")

        inputs = [self.network.get_input(i) for i in range(self.network.num_inputs)]
        profile = self.builder.create_optimization_profile()
        minshapes_dict = get_shape(minShapes)
        optshapes_dict = get_shape(optShapes)
        maxshapes_dict = get_shape(maxShapes)

        dynamic_inputs = False
        for input in inputs:
            log.info("Input '{}' with shape {} and dtype {}".format(input.name, input.shape, input.dtype))
            if -1 in input.shape:
                dynamic_inputs = True

                min_shape = minshapes_dict[input.name]
                opt_shape = optshapes_dict[input.name]
                max_shape = maxshapes_dict[input.name]
                profile.set_shape(input.name, min_shape, opt_shape, max_shape)
                log.info("Input '{}' Optimization Profile with shape MIN {} / OPT {} / MAX {}".format(
                    input.name, min_shape, opt_shape, max_shape))
            else:
                shape = [batch_size] + list(input.shape[1:])
                profile.set_shape(input.name, shape, shape, shape)
                log.info("Input '{}' Optimization Profile with shape {}".format(input.name, shape))
        if dynamic_inputs:
            self.config.add_optimization_profile(profile)

        outputs = [self.network.get_output(i) for i in range(self.network.num_outputs)]
        for output in outputs:
            log.info("Output '{}' with shape {} and dtype {}".format(output.name, output.shape, output.dtype))

    def set_mixed_precision(self):
        """
        Experimental precision mode.
        Enable mixed-precision mode. When set, the layers defined here will be forced to FP16 to maximize
        INT8 inference accuracy, while having minimal impact on latency.
        """
        self.config.set_flag(trt.BuilderFlag.STRICT_TYPES)

        # All convolution operations in the first four blocks of the graph are pinned to FP16.
        # These layers have been manually chosen as they give a good middle-point between int8 and fp16
        # accuracy in COCO, while maintining almost the same latency as a normal int8 engine.
        # To experiment with other datasets, or a different balance between accuracy/latency, you may
        # add or remove blocks.
        for i in range(self.network.num_layers):
            layer = self.network.get_layer(i)
            if layer.type == trt.LayerType.CONVOLUTION and any([
                    # AutoML Layer Names:
                    "/stem/" in layer.name,
                    "/blocks_0/" in layer.name,
                    "/blocks_1/" in layer.name,
                    "/blocks_2/" in layer.name,
                    # TFOD Layer Names:
                    "/stem_conv2d/" in layer.name,
                    "/stack_0/block_0/" in layer.name,
                    "/stack_1/block_0/" in layer.name,
                    "/stack_1/block_1/" in layer.name,
                ]):
                self.network.get_layer(i).precision = trt.DataType.HALF
                log.info("Mixed-Precision Layer {} set to HALF STRICT data type".format(layer.name))

    def fix_fp16_network(self, network_definition):
        """
        Mixed precision on TensorRT can generate scores very far from Pytorch because of some operator being saturated.
        Indeed, FP16 can't store very large and very small numbers like FP32.
        Here, we search for some patterns of operators to keep in FP32, in most cases, it is enough to fix the inference
        and don't hurt performances.
        :param network_definition: graph generated by TensorRT after parsing ONNX file (during the model building)
        :return: patched network definition
        """
        # search for patterns which may overflow in FP16 precision, we force FP32 precisions for those nodes
        count = 0
        count1 = 0
        for layer_index in range(network_definition.num_layers - 1):
            layer = network_definition.get_layer(layer_index)
            next_layer = network_definition.get_layer(layer_index + 1)
            if layer.type == trt.LayerType.MATRIX_MULTIPLY:
                layer.precision = trt.DataType.HALF
                layer.set_output_type(index=0, dtype=trt.DataType.HALF)
                log.info("set current layer {} in float16".format(layer.name))
            if layer.type == trt.LayerType.ELEMENTWISE:
                layer.__class__ = trt.IElementWiseLayer
                if layer.op == trt.ElementWiseOperation.SUM or layer.op == trt.ElementWiseOperation.SUB:
                    layer.precision = trt.DataType.HALF
                    layer.set_output_type(index=0, dtype=trt.DataType.HALF)
                    log.info("set current layer {} in float16, num_inputs={}, num_outputs={}".format(layer.name, layer.num_inputs, layer.num_outputs))
                    # log.info("set current layer {} in float16".format(layer.get_input(0).name))
                    # log.info("set current layer {} in float16".format(layer.get_input(1).name))
                    # log.info("set current layer {} in float16".format(layer.get_output(0).name))

            # POW operation usually followed by mean reduce
            if layer.type == trt.LayerType.ELEMENTWISE and next_layer.type == trt.LayerType.REDUCE:
                # casting to get access to op attribute
                layer.__class__ = trt.IElementWiseLayer
                next_layer.__class__ = trt.IReduceLayer
                if layer.op == trt.ElementWiseOperation.POW:
                    count1 += 1
                    layer.precision = trt.DataType.FLOAT
                    next_layer.precision = trt.DataType.FLOAT
                    layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)
                    next_layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)
                    log.info("set current layer {} in float32".format(layer.name))
                    log.info("set next layer {} in float32".format(next_layer.name))
            # if layer.type == trt.LayerType.SOFTMAX:
            #     count += 1
            #     # if count <= 5:
            #     layer.precision = trt.DataType.FLOAT
            #     layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)
            #     log.info("set current layer {} in float32".format(layer.name))

        return network_definition

    def fix_fp16_network1(self, network_definition):
        """
        Mixed precision on TensorRT can generate scores very far from Pytorch because of some operator being saturated.
        Indeed, FP16 can't store very large and very small numbers like FP32.
        Here, we search for some patterns of operators to keep in FP32, in most cases, it is enough to fix the inference
        and don't hurt performances.
        :param network_definition: graph generated by TensorRT after parsing ONNX file (during the model building)
        :return: patched network definition
        """
        # search for patterns which may overflow in FP16 precision, we force FP32 precisions for those nodes
        count = 0
        for layer_index in range(network_definition.num_layers - 1):
            layer = network_definition.get_layer(layer_index)
            next_layer = network_definition.get_layer(layer_index + 1)
            # POW operation usually followed by mean reduce
            if layer.type == trt.LayerType.ELEMENTWISE and next_layer.type == trt.LayerType.REDUCE:
                # casting to get access to op attribute
                if count >= 8:
                    layer.__class__ = trt.IElementWiseLayer
                    next_layer.__class__ = trt.IReduceLayer
                    if layer.op == trt.ElementWiseOperation.POW:
                        layer.precision = trt.DataType.FLOAT
                        next_layer.precision = trt.DataType.FLOAT
                    layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)
                    next_layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)
            if layer.type == trt.LayerType.SOFTMAX:
                count += 1
                if count >= 8:
                    layer.precision = trt.DataType.FLOAT
                    layer.set_output_type(index=0, dtype=trt.DataType.FLOAT)

        return network_definition

    def create_engine(self, engine_path, precision, calib_input=None, calib_cache=None, calib_num_images=5000,
                      calib_batch_size=8):
        """
        Build the TensorRT engine and serialize it to disk.
        :param engine_path: The path where to serialize the engine to.
        :param precision: The datatype to use for the engine, either 'fp32', 'fp16', 'int8', or 'mixed'.
        :param calib_input: The path to a directory holding the calibration images.
        :param calib_cache: The path where to write the calibration cache to, or if it already exists, load it from.
        :param calib_num_images: The maximum number of images to use for calibration.
        :param calib_batch_size: The batch size to use for the calibration process.
        """
        engine_path = os.path.realpath(engine_path)
        engine_dir = os.path.dirname(engine_path)
        os.makedirs(engine_dir, exist_ok=True)
        log.info("Building {} Engine in {}".format(precision, engine_path))

        inputs = [self.network.get_input(i) for i in range(self.network.num_inputs)]


        if precision in ["fp16", "int8", "mixed"]:
            if not self.builder.platform_has_fast_fp16:
                log.warning("FP16 is not supported natively on this platform/device")
            self.config.set_flag(trt.BuilderFlag.FP16)
            # https://github.com/NVIDIA/TensorRT/issues/1196 (sometimes big diff in output when using FP16)
            self.config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            # self.config.set_flag(trt.BuilderFlag.STRICT_TYPES)
            self.network = self.fix_fp16_network(self.network)

        # return
        if precision in ["int8", "mixed"]:
            if not self.builder.platform_has_fast_int8:
                log.warning("INT8 is not supported natively on this platform/device")
            self.config.set_flag(trt.BuilderFlag.INT8)
            self.config.int8_calibrator = EngineCalibrator(calib_cache)
            if calib_cache is None or not os.path.exists(calib_cache):
                calib_shapes = [[calib_batch_size, 512, 800], [calib_batch_size, 256, 4000]]
                calib_dtypes = []
                for input in inputs:
                    calib_dtype = trt.nptype(input.dtype)
                    calib_dtypes.append(calib_dtype)
                self.config.int8_calibrator.set_image_batcher(
                    ImageBatcher(calib_input, calib_shapes, calib_dtypes, max_num_images=calib_num_images,
                                 exact_batches=True, shuffle_files=True))

        engine_bytes = None
        try:
            engine_bytes = self.builder.build_serialized_network(self.network, self.config)
        except AttributeError:
            engine = self.builder.build_engine(self.network, self.config)
            engine_bytes = engine.serialize()
            del engine
        assert engine_bytes
        with open(engine_path, "wb") as f:
            log.info("Serializing engine to file: {:}".format(engine_path))
            f.write(engine_bytes)


def main(args):
    builder = EngineBuilder(args.verbose, args.workspace)
    builder.create_network(args.onnx, args.batch_size, args.dynamic_batch_size, args.minShapes, args.optShapes, args.maxShapes)
    if args.precision == "mixed":
        builder.set_mixed_precision()
    builder.create_engine(args.engine, args.precision, args.calib_input, args.calib_cache, args.calib_num_images,
                          args.calib_batch_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--onnx", required=True,
                        help="The input ONNX model file to load")
    parser.add_argument("-e", "--engine", required=True,
                        help="The output path for the TRT engine")
    parser.add_argument("-b", "--batch_size", default=1, type=int,
                        help="The static batch size to build the engine with, default: 1")
    parser.add_argument("-d", "--dynamic_batch_size", default=None,
                        help="Enable dynamic batch size by providing a comma-separated MIN,OPT,MAX batch size, "
                             "if this option is set, --batch_size is ignored, example: -d 1,16,32, "
                             "default: None, build static engine")
    parser.add_argument("--minShapes", default=None, type=str,
                        help="The min shape to build the engine with, default: 1")
    parser.add_argument("--optShapes", default=None, type=str,
                        help="The opt shape to build the engine with, default: 1")
    parser.add_argument("--maxShapes", default=None, type=str,
                        help="The max shape to build the engine with, default: 1")
    parser.add_argument("-p", "--precision", default="fp16", choices=["fp32", "fp16", "int8", "mixed"],
                        help="The precision mode to build in, either fp32/fp16/int8/mixed, default: fp16")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable more verbose log output")
    parser.add_argument("-w", "--workspace", default=8, type=int,
                        help="The max memory workspace size to allow in Gb, default: 8")
    parser.add_argument("--calib_input",
                        help="The directory holding images to use for calibration")
    parser.add_argument("--calib_cache", default=None,
                        help="The file path for INT8 calibration cache to use, default: ./calibration.cache")
    parser.add_argument("--calib_num_images", default=5000, type=int,
                        help="The maximum number of images to use for calibration, default: 5000")
    parser.add_argument("--calib_batch_size", default=4, type=int,
                        help="The batch size for the calibration process, default: 8")
    args = parser.parse_args()
    if args.precision in ["int8", "mixed"] and not (args.calib_input or os.path.exists(args.calib_cache)):
        parser.print_help()
        log.error("When building in int8 or mixed precision, --calib_input or an existing --calib_cache file is required")
        sys.exit(1)
    main(args)
