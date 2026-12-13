% Script that computes the frangi's manual mask for manual segmentation
% Tests on Sainte Justine's data

% --- created function for testing mert cezar 8 february

frangiOption.scaleInf = 1;
frangiOption.scaleSup = 10;%15; % I1,I5 : 10
frangiOption.scaleRatio = 1;
frangiOption.BoW = true; % True if black tubes on white background; False otherwise

thConnComp = 0.001; %10^-15;%0.03; %I1,I5 : 0.001;
newScale =1;
thBW = 0.02; %%0.02; % I1: 0.005; I3 :0.005; I5 =.004; I6 = 0.004;

options = struct( ...
	'FrangiScaleRange', [frangiOption.scaleInf frangiOption.scaleSup], ...
	'FrangiScaleRatio', frangiOption.scaleRatio, ...
	'FrangiBetaOne', 0.5, ...
	'FrangiBetaTwo', 15, ...
	'verbose',false, ...
	'BlackWhite',frangiOption.BoW);


RltDirectory = 'Frangi Masks/';

% load ('SelectData.mat');
load('Copy_of_SelectData.mat') 


nbImg = size (imagePathArray,2); 

for i = 2:2%nbImg
	imagePath = imagePathArray{i};
				

% Getting rif of black surroundings
        if (i>=4)
            I = improcess(imagePath);
            if (i == 4) || (i >= 7)
                I = I(2:511,10:502);  % ----- this line used to be 5:1022, 20:1005 mc 
                
            else if (i==5)
                 I = I(46:489,13:498); %------- same here, 46:979, 27:997 mc 
                else if (i==6)
                        I = I(12:500,2:504); % -----as well, 24:1001 5:1008 mc
                    end
                end
            end
            
            if (newScale ~= 1)
                I = imadjust(mat2gray(imresize(I,newScale)));
            end
        else
            I = improcess(imagePath,newScale);
        end
        
     imgFile = [RltDirectory 'Original_' num2str(i) '.png'];
imwrite (I,imgFile,'png');
        
    IvesselMask = FrangiFilter2D(I,options);
    
    tub = mat2gray(IvesselMask);
    
    TubFile = [RltDirectory 'frangiRlt_' num2str(i) '.png'];
    
    imwrite (tub,TubFile,'png');

    % Select the right thConnComp
%     if (i == 3)
%         thConnComp = 0.01;
%     else
%         thConnComp = 0.03;
%     end

    IvesselMask = extractConnComp(tub,thConnComp,thBW);
    
    TubFile = [RltDirectory 'frangiMask_' num2str(i) '.mat'];
    
    save(TubFile,'IvesselMask');
    
    TubFile = [RltDirectory 'frangiMask_' num2str(i) '.png'];
    imwrite (IvesselMask,TubFile,'png');
    figure(i), imshow(IvesselMask);
    i
end
