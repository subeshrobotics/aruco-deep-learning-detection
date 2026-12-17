%% Multi-Architecture ArUco Classification Benchmark (ResNet-18 / GoogLeNet / AlexNet)
% Unified transfer-learning script used to benchmark three pretrained CNN
% architectures across distorted 100-class ArUco datasets (File 2 & File 3).
%
% Supported modelName values: 'resnet18' | 'googlenet' | 'alexnet'

clear; clc; close all;
rng(0);

%% Configuration
modelName  = 'googlenet';                     % 'resnet18', 'googlenet', or 'alexnet'
dataDir    = fullfile(pwd, 'data', 'File3');  % Dataset directory
numClasses = 100;
trainRatio = 0.75;
miniBatch  = 32;
maxEpochs  = 10;                              % 5 epochs for File 2 Gnet/Anet; 10 for full runs
learnRate  = 0.0002;

%% Build Modified Network Architecture
switch lower(modelName)
    case 'resnet18'
        baseNet   = resnet18;
        lgraph    = layerGraph(baseNet);
        inputSize = baseNet.Layers(1).InputSize(1:2);
        lgraph    = replaceLayer(lgraph, 'fc1000', ...
            fullyConnectedLayer(numClasses, 'Name', 'fc_aruco'));
        lgraph    = replaceLayer(lgraph, 'ClassificationLayer_predictions', ...
            classificationLayer('Name', 'classoutput_aruco'));

    case 'googlenet'
        baseNet   = googlenet;
        lgraph    = layerGraph(baseNet);
        inputSize = baseNet.Layers(1).InputSize(1:2);
        lgraph    = replaceLayer(lgraph, 'loss3-classifier', ...
            fullyConnectedLayer(numClasses, 'Name', 'fc_aruco'));
        lgraph    = replaceLayer(lgraph, 'output', ...
            classificationLayer('Name', 'classoutput_aruco'));

    case 'alexnet'
        baseNet   = alexnet;
        layers    = baseNet.Layers;
        inputSize = layers(1).InputSize(1:2); % [227 227]
        layers(end-2) = fullyConnectedLayer(numClasses, 'Name', 'fc_aruco');
        layers(end)   = classificationLayer('Name', 'classoutput_aruco');
        lgraph    = layers;

    otherwise
        error('Unsupported modelName: %s (choose resnet18, googlenet, or alexnet)', modelName);
end
clear baseNet;

%% Load Dataset & Split
imds = imageDatastore(dataDir, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @(f) preprocessMarker(f, inputSize));

[imdsTrain, imdsTest] = splitEachLabel(imds, trainRatio, 'randomized');

%% Train & Evaluate
options = trainingOptions('sgdm', ...
    'MiniBatchSize', miniBatch, ...
    'MaxEpochs', maxEpochs, ...
    'InitialLearnRate', learnRate, ...
    'ValidationData', imdsTest, ...
    'ValidationFrequency', 50, ...
    'Plots', 'training-progress', ...
    'Verbose', true);

trainedNet = trainNetwork(imdsTrain, lgraph, options);

testPred = classify(trainedNet, imdsTest);
acc = mean(testPred == imdsTest.Labels);
fprintf('[%s] Test Accuracy: %.2f%%\n', upper(modelName), 100 * acc);

[cm, classLabels] = confusionmat(imdsTest.Labels, testPred);
figure('Name', [upper(modelName) ' Confusion Matrix'], 'Color', 'w');
heatmap(classLabels, classLabels, cm);
title(sprintf('%s Test Accuracy = %.1f%%', upper(modelName), 100 * acc));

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
