import { describe, expect, it } from 'vitest';
import { colorFor, fmt, isNeuralNetwork, num, shortModel } from './format';
import { runPath } from './api';

describe('format helpers', () => {
  it('formats numbers in Turkish locale and dashes missing values', () => {
    expect(fmt(2.16082, 2)).toBe('2,16');
    expect(fmt(null)).toBe('—');
    expect(fmt(Number.NaN)).toBe('—');
  });

  it('reads only finite numbers from rows', () => {
    expect(num({ a: 1.5 }, 'a')).toBe(1.5);
    expect(num({ a: 'x' }, 'a')).toBeNull();
    expect(num(undefined, 'a')).toBeNull();
  });

  it('keeps model labels and colours stable', () => {
    expect(shortModel('LinearRegression')).toBe('LR');
    expect(shortModel('RBFRegressor')).toBe('RBF');
    expect(colorFor('GRU')).toBe(colorFor('GRU', 5));
    expect(isNeuralNetwork('LinearRegression')).toBe(false);
    expect(isNeuralNetwork('LSTM')).toBe(true);
  });
});

describe('runPath', () => {
  it('adds run and extra query parameters only when given', () => {
    expect(runPath('experiments/D2')).toBe('experiments/D2');
    expect(runPath('experiments/D2', 'r1')).toBe('experiments/D2?run_id=r1');
    expect(runPath('experiments/D2/predictions', 'r1', 'seed=3')).toBe('experiments/D2/predictions?run_id=r1&seed=3');
  });
});
