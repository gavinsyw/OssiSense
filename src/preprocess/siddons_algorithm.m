
function distances = siddons_algorithm(rayp,theta,numx,numy,threshold)
    % point: [x, y] coordinates of a point on the line
    % theta: angle of the line

    rayx = rayp(1);
    rayy = rayp(2);
    dx = 1/(numx - 1);
    dy = 1/(numy - 1);
    x = (-floor(numx/2):1:floor(numx/2))/(numx-1);
    y = (-floor(numy/2):1:floor(numy/2))/(numy-1);
     % y = linspace(floor(numy/2)/(numy-1), -floor(numy/2)/(numy-1), numy);

    distances = zeros(numx, numy);

    slope = tan(theta + pi/2);

    for j = 1 : numy
        for i = 1 : numx
        
            x1 = x(i);
            y1 = y(j);
            % Square boundaries
            x_min = x1 - dx/2;
            x_max = x1 + dx/2;
            y_min = y1 - dy/2;
            y_max = y1 + dy/2;
            % Intersection points
            intersections = [];
            
        
            % Check intersection with vertical lines of the square
            y_at_x_min = slope * (x_min - rayx) + rayy;
            
            if y_at_x_min >= y_min && y_at_x_min <= y_max
                intersections = [intersections; x_min, y_at_x_min];
            end
        
            y_at_x_max = slope * (x_max - rayx) + rayy;
            if y_at_x_max >= y_min && y_at_x_max <= y_max
                intersections = [intersections; x_max, y_at_x_max];
            end
        
            % Check intersection with horizontal lines of the square
            if slope ~= 0
                x_at_y_min = (y_min - rayy) / slope + rayx;
                if x_at_y_min >= x_min && x_at_y_min <= x_max  
                        if isempty(intersections) || (~isempty(intersections) && ~any(ismember(intersections, [x_at_y_min, y_min], 'rows')))
                            intersections = [intersections; x_at_y_min, y_min];
                        end
                end
            
                x_at_y_max = (y_max - rayy) / slope + rayx;
                if x_at_y_max >= x_min && x_at_y_max <= x_max 
                    if isempty(intersections) || (~isempty(intersections) && ~any(ismember(intersections, [x_at_y_max, y_max], 'rows')))
                        intersections = [intersections; x_at_y_max, y_max];
                    end
                end
            end
            % display(intersections);
     
            % Calculate distance between intersection points if there are two
            if size(intersections, 1) == 2
                distance = sqrt((intersections(1,1) - intersections(2,1))^2 + (intersections(1,2) - intersections(2,2))^2);
        
                distances(i,j) = distance;
             


                

            end
        end
    end
end
