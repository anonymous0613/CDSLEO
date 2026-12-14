function [xmax, xmin] = getXBounds(funNum)
    switch funNum
        case 1
            xmax = 100;
            xmin = -100;
        case 2
            xmax = 5;
            xmin = -5;
        case 3
            xmax = 32;
            xmin = -32;
        case 4
            xmax = 100;
            xmin = -100;
        case 5
            xmax = 5;
            xmin = -5;
        case 6
            xmax = 32;
            xmin = -32;
        case 7
            xmax = 100;
            xmin = -100;
        case 8
            xmax = 100;
            xmin = -100;
        case 9
            xmax = 5;
            xmin = -5;
        case 10
            xmax = 32;
            xmin = -32;
        case 11
            xmax = 100;
            xmin = -100;
        case 12
            xmax = 100;
            xmin = -100;
        case 13
            xmax = 100;
            xmin = -100;
        case 14
            xmax = 100;
            xmin = -100;
        case 15
            xmax = 100;
            xmin = -100;
        otherwise
            error('Invalid function number');
    end
end
