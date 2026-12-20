function test_numeric_inputs()
%TEST_NUMERIC_INPUTS Mixed numeric types must preserve fractional columns.
x = {int8([1;2]),[.1;.3]};
z = {[1;2],[.1;.3]};
y = {int8([1;-1])};
d = {[1;-1]};
o = struct('alpha',.01,'beta',.1,'gamma',.03,'flagEta','line', ...
    'nIter',4,'absTol',0,'flagRC',false);
a = AGILE_train(x,{int8(1),.1},y,o);
b = AGILE_train(z,{1,.1},d,o);
assert(norm(a-b)<1e-10);
[~,s] = AGILE_test(x,[.333;.2],o);
assert(norm(s{1}-[.353;.726]/2)<1e-12);
try
    benchmark_prediction('object-test','');
    error('Official Test cannot be used for selection.');
catch err
    assert(strcmp(err.identifier,'AGILE:Dataset'));
end
disp('AGILE numeric input and test partition checks passed.');
end
