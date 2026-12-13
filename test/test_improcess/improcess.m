function I = improcess (image,newScale)
% I = improcess (image,newScale)
% function that read the input image and resize
% the image
% Project:  Vesselness-Laplacian Eigenmaps method 

% INPUT:
%   - image : path to the image file
%   - newScale  : specified scale to resize the image (byDefault newScale = 1)

% OUTPUT:
%   - I : the processed image


% Created By Faten M'hiri (faten.mhiri@gmail.com) 14/05/2012
% Update 26/07/2012

% Process input variables  
if (nargin < 2)
    newScale =  1;
end

% Read image
I=imread (image); 

% Convert into double grayscale image
if (size(I,3)==4) % In case of TIFF format : 4-channel CMYK image 
        I = I (:,:,1);
else if (ndims(I) == 3)
         I = rgb2gray(I);
     end
end
I = im2double(I);

% Resize image
if (newScale ~= 1)
    I = imadjust(mat2gray(imresize(I,newScale)));
end

% Enhance image's contrast by histogram equalization
% if (equalize == 1)
%     I = histeq(I);
% end

end