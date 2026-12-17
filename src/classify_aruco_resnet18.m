%% ArUco Marker 100-Class Classification — ResNet-18 Transfer Learning
% Fine-tunes a pretrained ResNet-18 CNN (Rnet) using MATLAB Deep Learning
% Toolbox to classify 100 distorted ArUco marker IDs (File 2 / File 3
% datasets) with a 75/25 stratified train/validation split.
%
% Expected dataset folder layout:
%   data/File3/<class_00>/*.png ... data/File3/<class_99>/*.png

clear; clc; close all;
rng(0);

%% Configuration
dataDir    = fullfile(pwd, 'data', 'File3');  % Update to File2 or File3 path
numClasses = 100;                             % 100 ArUco marker IDs
trainRatio = 0.75;                            % 75% training / 25% test split
miniBatch  = 32;
maxEpochs  = 10;
learnRate  = 0.0002;

%% Load & Adapt Pretrained ResNet-18 Architecture
net    = resnet18;
lgraph = layerGraph(net);
inputSize = net.Layers(1).InputSize(1:2);     % [224 224] for ResNet-18
clear net;

newFC    = fullyConnectedLayer(numClasses, 'Name', 'fc_aruco', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10);
newClass = classificationLayer('Name', 'classoutput_aruco');

lgraph = replaceLayer(lgraph, 'fc1000', newFC);
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', newClass);

%% Prepare ImageDatastore (Convert Grayscale/Binary Markers to 3-Channel RGB)
imds = imageDatastore(dataDir, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @(f) preprocessMarker(f, inputSize));

[imdsTrain, imdsTest] = splitEachLabel(imds, trainRatio, 'randomized');

%% Training Options (SGDM, Single GPU)
options = trainingOptions('sgdm', ...
    'MiniBatchSize', miniBatch, ...
    'MaxEpochs', maxEpochs, ...
    'InitialLearnRate', learnRate, ...
    'ValidationData', imdsTest, ...
    'ValidationFrequency', 50, ...
    'Plots', 'training-progress', ...
    'Verbose', true);

%% Train & Evaluate
trainedNet = trainNetwork(imdsTrain, lgraph, options);

testPred = classify(trainedNet, imdsTest);
acc = mean(testPred == imdsTest.Labels);
fprintf('ResNet-18 Test Accuracy: %.2f%%\n', 100 * acc);

[cm, classLabels] = confusionmat(imdsTest.Labels, testPred);
figure('Name', 'ResNet-18 ArUco Confusion Matrix', 'Color', 'w');
heatmap(classLabels, classLabels, cm);
title(sprintf('ResNet-18 Test Accuracy = %.1f%%', 100 * acc));

%% Helper
function imgOut = preprocessMarker(filePath, targetSize)
    img = imread(filePath);
    img = imresize(img, targetSize);
    if size(img, 3) == 1
        imgOut = repmat(img, [1, 1, 3]);
    else
        imgOut = img(:, :, 1:3);
    end
end
