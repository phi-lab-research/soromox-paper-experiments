import { gains } from './animate_pid_optimization_loss.js';
import { planning } from './animate_receding_horizon.js';
import { contact } from './animate_contact_force_and_error.js';
import { identification } from './animate_identification_errors.js';
import { setpoint } from './animate_regulation_and_tracking.js';
import { impedance } from './animate_impedance_control.js';
import { gray, sat } from './drawing.js';
import { learning } from './animate_parallel_ppo.js';

export function applications(g) {
  const { text, flow, note, layer, header } = g;
  // Animate the forward calculation, then the feedback or gradient path.
  function method(
    t,
    labels,
    feedback,
    equation,
    explain,
    description,
    reverse = false,
    feedbackIndex = 0,
  ) {
    const icons = {
      material: ['parameters', 'arm', 'markers', 'fit'],
      control: ['reference', 'feedback', 'arm', 'configuration'],
    }[equation];
    flow(labels, t, {
      loop: feedback,
      y: 396,
      h: 202,
      size: 32,
      icons,
      period: 1.14,
      reverse,
      feedbackIndex,
    });
    layer(sat((t - 2.2) / 0.55), 0, 0, () => g.math(equation, 960, 730, 60));
    layer(sat((t - 3.75) / 0.5), 0, 0, () => text(explain, 960, 848, 36, gray));
    note(description);
  }
  function control(t) {
    header(
      'Application Case Studies     /     Model-based control',
      'Feedback control in configuration space',
    );
    return method(
      t,
      ['Reference', 'Controller', 'Soft robot|dynamics', 'Configuration'],
      'Measured configuration and velocity',
      'control',
      'The controller can evaluate model terms at the current or desired state.',
      'The controllers differ in how they use the robot model to compute feedback forces.',
      false,
      1,
    );
  }
  return {
    identification: (t) => identification(g, t, method),
    control,
    setpoint: setpoint(g),
    impedance: (t) => impedance(g, t),
    gains: (t) => gains(g, t),
    contact: (t) => contact(g, t),
    planning: (t) => planning(g, t),
    learning: learning(g),
  };
}
