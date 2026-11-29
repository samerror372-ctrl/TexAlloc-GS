"""Detached, image-mean-normalized RGB weights; SSIM and density gradients stay raw."""
import torch


def rgb_weights(target,image,gt_tensor,render_tensor,gt_amplitude,render_amplitude,amplitude,config):
    with torch.no_grad():
        fgt=(gt_tensor[0,0]+gt_tensor[0,2]).clamp_min(0).detach()
        fr=(render_tensor[0,0]+render_tensor[0,2]).clamp_min(0)
        response=torch.maximum(gt_amplitude,render_amplitude)
        flat=response<=config['noise_floor']
        reliability=((response-config['noise_floor'])/(config['reliable_amplitude']-config['noise_floor'])).clamp(0,1)
        delta=((fgt-fr.detach())/(fgt+fr.detach()+1e-6)).clamp(-1,1)
        mu=reliability*(delta>config['tau'])
        mo=reliability*(delta<-config['tau'])
        mm=torch.where(flat,torch.ones_like(reliability),reliability*(delta.abs()<=config['tau']))
        mu=torch.where(flat,0.,mu);mo=torch.where(flat,0.,mo)
        error=(image.detach()-target).abs().mean(0)
        bad=((error-(config['colour_centre']-config['colour_half_width']))/(2*config['colour_half_width'])).clamp(0,1)
        good=1-bad
        boost=mm+mu+mo
        weight=1-amplitude*config['keep_reduction']*mm*good+amplitude*config['colour_boost']*boost*bad
        weight=weight/weight.mean().clamp_min(1e-8)
        return weight.detach()


def weighted_rgb_loss(target,image,weight,ssim):
    residual=image-target
    return .8*(weight*residual.abs()).mean()+2*(weight*residual.square()).mean()+.2*(1-ssim)
