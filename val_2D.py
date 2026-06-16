import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom


def _prepare_eval_array(tensor):
    array = tensor.cpu().detach().numpy()
    array = np.squeeze(array)
    if array.ndim not in (2, 3):
        raise ValueError(
            "Expected evaluation input with 2 or 3 dims after squeeze, got shape {}".format(array.shape)
        )
    return array


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    else:
        return 0, 0


def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
    image = _prepare_eval_array(image)
    label = _prepare_eval_array(label)
    prediction = np.zeros_like(label)
    if image.ndim == 2:
        x, y = image.shape
        image_resized = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(image_resized).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(
                net(input), dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
    else:
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                out = torch.argmax(torch.softmax(
                    net(input), dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list


def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    image = _prepare_eval_array(image)
    label = _prepare_eval_array(label)
    prediction = np.zeros_like(label)
    if image.ndim == 2:
        x, y = image.shape
        image_resized = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(image_resized).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
    else:
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                output_main, _, _, _ = net(input)
                out = torch.argmax(torch.softmax(
                    output_main, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list